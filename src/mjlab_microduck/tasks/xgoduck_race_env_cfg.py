"""XgoDuck Racing ("Speed Duck") flat-ground sprint, carve, and braking task.

Builds on the passive-roller swizzle recipe while keeping exact 61D actor obs
and 14D action compatibility with `xgoduck_runtime_arduino`:
  - Curriculum-ramps `vel_scale` from 0.35 -> 1.0 m/s on both wheel and body speed.
  - Relaxes damping and torque penalties for energetic push-offs while staying
    within Feetech HD1910M thermal/mechanical budgets.
  - Adds a forward racing tuck (`forward_lean`), lower crouch margin, and
    carve-aware leg symmetry (symmetric when straight, relaxed when turning).
  - Replaces reverse locomotion with active braking (`race_braking_reward`,
    un-cheatable via squared xy speed so reversing cannot farm stop reward).
  - Keeps head at HOME and retains XgoDuck tire/bearing friction and push DR.
"""

from copy import deepcopy
from dataclasses import replace
from math import radians

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.robot.xgoduck_roller_constants import (
    XGODUCK_ROLLER_ROBOT_CFG,
    XGODUCK_ROLLER_STAND_Z,
    XGODUCK_WHEEL_RADIUS,
)

from . import mdp
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
)
from .xgoduck_physics import configure_xgoduck_physics
from .xgoduck_velocity_swizzle_env_cfg import (
    TIRE_SLIDING_FRICTION_NOMINAL,
    TIRE_SLIDING_FRICTION_RANGE,
    WHEEL_BEARING_FRICTION_NOMINAL,
    WHEEL_BEARING_FRICTION_RANGE,
    XgoduckSwizzleRlCfg,
    swizzle_standing_curriculum,
)


RACE_VEL_SCALE_START = 0.35
RACE_VEL_SCALE_END = 1.0
RACE_VEL_SCALE_START_STEP = 500 * 24
RACE_VEL_SCALE_END_STEP = 3500 * 24


def race_vel_scale_curriculum(
    env,
    env_ids,
    reward_names: tuple[str, ...],
    start_scale: float,
    end_scale: float,
    start_step: int,
    end_step: int,
) -> torch.Tensor:
    """Linearly ramp `vel_scale` on live RewardManager terms."""
    del env_ids
    step = float(env.common_step_counter)
    if step <= start_step:
        progress = 0.0
    elif step >= end_step:
        progress = 1.0
    else:
        progress = (step - start_step) / max(1.0, float(end_step - start_step))
    progress = min(1.0, max(0.0, progress))
    scale = start_scale + (end_scale - start_scale) * progress
    for name in reward_names:
        env.reward_manager.get_term_cfg(name).params["vel_scale"] = scale
    return torch.tensor([scale], device=env.device)


def race_braking_reward(
    env,
    command_name: str = "twist",
    vel_std: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward stopping when cmd_x < 0 without allowing reverse-speed farming."""
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    braking_strength = torch.clamp(-cmd_x, min=0.0)
    asset = env.scene[asset_cfg.name]
    lin_vel_xy = torch.nan_to_num(
        asset.data.root_link_lin_vel_b[:, :2], nan=0.0, posinf=0.0, neginf=0.0
    )
    speed_sq = torch.sum(torch.square(lin_vel_xy), dim=-1)
    return braking_strength * torch.exp(-speed_sq / (vel_std * vel_std))


def carve_aware_leg_symmetry_reward(
    env,
    command_name: str = "twist",
    heading_std: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Enforce mirror symmetry on straights; relax it during high-speed carves."""
    sym = mdp.leg_symmetry_reward(env, asset_cfg=asset_cfg)
    heading_err = env.command_manager.get_command(command_name)[:, 2]
    straight_gate = torch.exp(-(heading_err ** 2) / (heading_std ** 2))
    return sym * straight_gate


class XgoduckRaceCommand(mdp.RelativeHeadingVelocityCommand):
    """Sample stand, straight sprint, carving sprint+turn, and active braking."""

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        count = len(env_ids)
        if count == 0:
            return
        x_lo, x_hi = self.cfg.ranges.lin_vel_x
        turn_lo, turn_hi = self.cfg.ranges.ang_vel_z
        if not (x_lo < 0.0 < x_hi and turn_lo < 0.0 < turn_hi):
            raise ValueError("Race command modes require signed push/brake and heading ranges")

        standing = torch.rand(count, device=self.device) < self.cfg.rel_standing_envs
        u = torch.rand(count, device=self.device)
        straight = ~standing & (u < 0.35)
        carve = ~standing & (u >= 0.35) & (u < 0.80)
        brake = ~standing & (u >= 0.80)

        epsilon = torch.finfo(self.vel_command_b.dtype).eps
        straight_push = torch.empty(count, device=self.device).uniform_(0.20, x_hi)
        carve_push = torch.empty(count, device=self.device).uniform_(0.25, x_hi)
        brake_cmd = -torch.empty(count, device=self.device).uniform_(0.15, -x_lo)

        turn_left = torch.rand(count, device=self.device) < 0.5
        heading = torch.where(
            turn_left,
            torch.empty(count, device=self.device).uniform_(epsilon, turn_hi),
            -torch.empty(count, device=self.device).uniform_(epsilon, -turn_lo),
        )

        cmd_x = torch.zeros(count, device=self.device)
        cmd_x = torch.where(straight, straight_push, cmd_x)
        cmd_x = torch.where(carve, carve_push, cmd_x)
        cmd_x = torch.where(brake, brake_cmd, cmd_x)

        self.vel_command_b[env_ids] = 0.0
        self.vel_command_b[env_ids, 0] = cmd_x
        self.vel_command_b[env_ids, 2] = torch.where(carve, heading, 0.0)
        self.is_standing_env[env_ids] = standing
        self.is_heading_env[env_ids] = carve
        self.is_forward_env[env_ids] = straight
        self.is_world_env[env_ids] = False

        quat = self.robot.data.root_link_quat_w[env_ids]
        w, x, y, z = quat.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        self._target_heading_w[env_ids] = yaw + self.vel_command_b[env_ids, 2]
        self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    def _update_command(self) -> None:
        super()._update_command()
        self.vel_command_b[~self.is_heading_env, 2] = 0.0
        self.vel_command_b[self.is_standing_env] = 0.0
        self.vel_command_w[:] = self.vel_command_b

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        with server.gui.add_folder(name.capitalize()):
            enabled = server.gui.add_checkbox("Enable", initial_value=True)
            push = server.gui.add_slider(
                "Push / Brake", min=-0.6, max=1.0, step=0.05, initial_value=0.0,
            )
            lateral = server.gui.add_slider(
                "Lateral (fixed zero)", min=-0.1, max=0.1, step=0.05,
                initial_value=0.0, disabled=True,
            )
            heading = server.gui.add_slider(
                "Heading error (rad)", min=-0.8, max=0.8,
                step=0.05, initial_value=0.0,
            )
            zero = server.gui.add_button("Zero")

            @zero.on_click
            def _(_event):
                push.value = 0.0
                heading.value = 0.0

        self._joystick_enabled = enabled
        self._joystick_sliders = [push, lateral, heading]
        self._joystick_get_env_idx = get_env_idx


class XgoduckRaceCommandCfg(mdp.RelativeHeadingVelocityCommandCfg):
    def build(self, env):
        return XgoduckRaceCommand(self, env)


def make_xgoduck_race_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = deepcopy(make_microduck_velocity_swizzle_env_cfg(play=play))
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_ROLLER_ROBOT_CFG)}
    cfg.actions["joint_pos"].joint_names = (r"^(?!passive_).*",)

    # Commands: straight sprint, carving sprint+turn, and active braking.
    cfg.commands["twist"] = XgoduckRaceCommandCfg(**vars(cfg.commands["twist"]))
    cfg.commands["twist"].ranges.lin_vel_x = (-0.6, 1.0)
    cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands["twist"].ranges.ang_vel_z = (-0.8, 0.8)
    cfg.commands["twist"].init_velocity_prob = 0.0
    cfg.commands["twist"].rel_standing_envs = 0.20
    cfg.commands["twist"].rel_forward_envs = 0.0

    # Keep head at HOME during racing.
    cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
    cfg.commands["head_pose"].zero_command_prob = 1.0
    cfg.curriculum.pop("head_pose_range", None)
    cfg.curriculum.pop("head_pose_tracking_weight", None)
    cfg.rewards["head_pose_tracking"].weight = 1.0
    cfg.rewards["head_pose_bias"] = RewardTermCfg(
        func=mdp.head_pose_bias_penalty,
        weight=3.0,
        params={"command_name": "head_pose", "tau_s": 1.0},
    )

    # Sensors, resets, and terminations matching XgoDuck roller model.
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.primary.pattern = r"^(ankle_left|ankle_right)$"
    cfg.scene.sensors = (*cfg.scene.sensors, ContactSensorCfg(
        name="wheel_ground_contact",
        primary=ContactMatch(
            mode="body", entity="robot",
            pattern=("left_front_tire", "left_rear_tire",
                     "right_front_tire", "right_rear_tire"),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="netforce", num_slots=1,
    ))
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = (
        "neck", "neck_pitch", "yaw_roll_motion", "jaw_soft",
    )
    cfg.terminations["nan_state"].params["sensor_names"] = ("feet_ground_contact",)

    # Observation noise matching XgoDuck IMU/encoder specs.
    cfg.observations["actor"].terms["joint_pos"].noise.n_min = -radians(1.0)
    cfg.observations["actor"].terms["joint_pos"].noise.n_max = radians(1.0)
    angular_noise = cfg.observations["actor"].terms["base_ang_vel"].noise
    angular_noise.n_min, angular_noise.n_max = -radians(10.0), radians(10.0)
    gravity_noise = cfg.observations["actor"].terms["projected_gravity"].noise
    gravity_noise.n_min, gravity_noise.n_max = -0.03, 0.03

    # Friction and bump-disturbance DR matching XgoDuck roller hardware.
    bearing = cfg.events["randomize_wheel_friction"]
    bearing.params["ranges"] = (
        (WHEEL_BEARING_FRICTION_NOMINAL,) * 2 if play
        else WHEEL_BEARING_FRICTION_RANGE
    )
    bearing.params["shared_random"] = False
    cfg.curriculum.pop("wheel_friction", None)
    cfg.events["randomize_tire_sliding_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", geom_names=(r"^(left|right)_(front|rear)_tire_collision$",),
            ),
            "ranges": (
                (TIRE_SLIDING_FRICTION_NOMINAL,) * 2 if play
                else TIRE_SLIDING_FRICTION_RANGE
            ),
            "operation": "abs",
            "axes": [0],
            "shared_random": True,
        },
    )
    max_push = {
        "x": (-0.35, 0.35), "y": (-0.35, 0.35),
        "roll": (-radians(20.0), radians(20.0)),
        "pitch": (-radians(20.0), radians(20.0)),
        "yaw": (-radians(20.0), radians(20.0)),
    }
    cfg.events["push_robot"].params["velocity_range"] = {
        axis: (0.0, 0.0) for axis in max_push
    }
    cfg.curriculum["push_velocity_scale"] = CurriculumTermCfg(
        func=mdp.push_velocity_linear_curriculum,
        params={"event_name": "push_robot", "max_velocity_range": max_push,
                "end_step": 2000 * 24},
    )

    # Speed Duck reward shaping.
    cfg.rewards["wheel_speed"].weight = 12.0
    cfg.rewards["wheel_speed"].params["wheel_radius"] = XGODUCK_WHEEL_RADIUS
    cfg.rewards["wheel_speed"].params["vel_scale"] = RACE_VEL_SCALE_START
    cfg.rewards["wheel_speed"].params["bidirectional"] = False

    cfg.rewards["body_speed"] = RewardTermCfg(
        func=mdp.skating_body_speed_reward,
        weight=8.0,
        params={
            "command_name": "twist",
            "vel_scale": RACE_VEL_SCALE_START,
            "bidirectional": False,
        },
    )
    cfg.rewards["braking"] = RewardTermCfg(
        func=race_braking_reward,
        weight=3.0,
        params={"command_name": "twist", "vel_std": 0.25},
    )
    cfg.rewards["forward_lean"].weight = 2.0
    cfg.rewards["forward_lean"].params.update(target_pitch=0.30, std=0.12)
    cfg.rewards["upright"].weight = 1.5
    cfg.rewards["com_height_target"].weight = 1.2
    cfg.rewards["com_height_target"].params.update(
        target_height_min=XGODUCK_ROLLER_STAND_Z - 0.030,
        target_height_max=XGODUCK_ROLLER_STAND_Z + 0.005,
    )
    cfg.rewards["leg_symmetry"] = RewardTermCfg(
        func=carve_aware_leg_symmetry_reward,
        weight=2.0,
        params={
            "command_name": "twist",
            "heading_std": 0.25,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["grounded"].weight = 1.0
    cfg.rewards["four_wheels_grounded"] = RewardTermCfg(
        func=mdp.four_wheels_grounded_reward,
        weight=0.3,
        params={"sensor_name": "wheel_ground_contact"},
    )
    cfg.rewards["body_ang_vel"].weight = -0.08

    # Relaxed damping for stronger push-offs while respecting HD1910M thermals.
    cfg.rewards["action_rate_l2"].weight = -1.0
    cfg.curriculum.pop("action_rate_weight", None)
    cfg.rewards["neck_action_rate_l2"].weight = -1.5
    cfg.rewards["joint_torques_l2"].weight = -0.005

    # Carving heading tracking curriculum.
    cfg.rewards["heading_tracking"].params["std"] = 0.45
    cfg.rewards["heading_tracking"].weight = 0.0
    cfg.curriculum["heading_hold_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "heading_hold",
            "weight_stages": [
                {"step": 0, "weight": 1.0},
                {"step": 750 * 24, "weight": 1.0},
                {"step": 1400 * 24, "weight": 0.5},
                {"step": 2000 * 24, "weight": 0.0},
            ],
        },
    )
    cfg.curriculum["heading_tracking_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "heading_tracking",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 750 * 24, "weight": 0.0},
                {"step": 1400 * 24, "weight": 1.5},
                {"step": 2000 * 24, "weight": 3.0},
            ],
        },
    )

    # Speed and standing-fraction curricula.
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=swizzle_standing_curriculum,
        params={
            "command_name": "twist",
            "start_fraction": 0.20,
            "end_fraction": 0.06,
            "end_step": 2000 * 24,
        },
    )
    cfg.curriculum["vel_scale"] = CurriculumTermCfg(
        func=race_vel_scale_curriculum,
        params={
            "reward_names": ("wheel_speed", "body_speed"),
            "start_scale": RACE_VEL_SCALE_START,
            "end_scale": RACE_VEL_SCALE_END,
            "start_step": RACE_VEL_SCALE_START_STEP,
            "end_step": RACE_VEL_SCALE_END_STEP,
        },
    )

    if play:
        cfg.commands["twist"].rel_standing_envs = 0.05
        cfg.rewards["wheel_speed"].params["vel_scale"] = RACE_VEL_SCALE_END
        cfg.rewards["body_speed"].params["vel_scale"] = RACE_VEL_SCALE_END
        cfg.rewards["heading_hold"].weight = 0.0
        cfg.rewards["heading_tracking"].weight = 3.0
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}

    return configure_xgoduck_physics(cfg)


XgoduckRaceRlCfg = replace(
    XgoduckSwizzleRlCfg,
    experiment_name="xgoduck_race",
    run_name="xgoduck_race",
    max_iterations=8000,
)
