"""Fast native C MuJoCo environment for XgoDuck Racing ("Speed Duck").

Mirrors `Mjlab-Race-Flat-XgoDuck` physics, HLS1910 BAM m6 actuator model,
encoder-through-backlash feedback, domain randomization, 61D/78D observation
layout, 22 reward terms, and curricula — running on native C `mujoco.mj_step`
for ~10-15k ctrl-steps/sec per CPU core on Apple Silicon.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# Exact joint order matching `xgoduck_runtime_arduino/python/rl_core.py` POLICY_IDS
# and `xgoduck_roller.onnx` metadata.
SERVO_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

WHEEL_JOINT_NAMES: tuple[str, ...] = (
    "passive_LF_wheel",
    "passive_LR_wheel",
    "passive_RF_wheel",
    "passive_RR_wheel",
)

TIRE_BODY_NAMES: tuple[str, ...] = (
    "left_front_tire",
    "left_rear_tire",
    "right_front_tire",
    "right_rear_tire",
)

TIRE_GEOM_NAMES: tuple[str, ...] = (
    "left_front_tire_collision",
    "left_rear_tire_collision",
    "right_front_tire_collision",
    "right_rear_tire_collision",
)

HEAD_BODY_NAMES: tuple[str, ...] = (
    "neck",
    "neck_pitch",
    "yaw_roll_motion",
    "jaw_soft",
)

# Home posture in SERVO_JOINT_NAMES order, matching XGODUCK_ROLLER_HOME_FRAME.
DEFAULT_ROLLER_JOINT_POS: np.ndarray = np.array(
    [
        0.0,
        0.0,
        math.radians(-10.0),
        math.radians(10.0),
        math.radians(20.0),
        math.radians(25.0),
        math.radians(25.0),
        0.0,
        0.0,
        0.0,
        0.0,
        math.radians(10.0),
        math.radians(-10.0),
        math.radians(-20.0),
    ],
    dtype=np.float64,
)

STAND_Z = 0.15481704568257137
WHEEL_RADIUS = 0.015  # 30 mm CAD tires

_ROBOT_ROOT = Path(__file__).resolve().parent.parent / "robot"
_ROLLER_XML = _ROBOT_ROOT / "xgoduck_roller" / "robot_backlash.xml"
_HLS1910_JSON = _ROBOT_ROOT / "xgoduck" / "params" / "1910_m6.json"

# BAM / STS3215 firmware constants matching `bam.feetech.STS3215Actuator`
# and `xgoduck_constants.py`.
_KP_FW = 5.0
_ERROR_GAIN = 0.166
_MAX_PWM = 0.97
_VIN_RANGE = (7.4, 8.0)
_VIN_NOMINAL = 7.7
_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
_VIN_MIN = 7.0
_STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
_STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)

_FRICTION_DOF_TYPE = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)

# Pose reward stds (leg joints only, matching microduck_velocity_swizzle_env_cfg).
_LEG_INDICES = np.array([0, 1, 2, 3, 4, 9, 10, 11, 12, 13], dtype=np.int64)
_NECK_INDICES = np.array([5, 6, 7, 8], dtype=np.int64)
_HIP_INDICES = np.array([0, 1, 2, 9, 10, 11], dtype=np.int64)
_LEFT_LEG_IDX = np.array([0, 1, 2, 3, 4], dtype=np.int64)
_RIGHT_LEG_IDX = np.array([9, 10, 11, 12, 13], dtype=np.int64)

_STD_STANDING_LEG = np.array(
    [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float64
)
_STD_WALKING_LEG = np.array(
    [0.30, 0.60, 0.40, 0.40, 0.25, 0.30, 0.60, 0.40, 0.40, 0.25], dtype=np.float64
)
_STD_RUNNING_LEG = np.array(
    [0.50, 0.80, 0.80, 0.80, 0.50, 0.50, 0.80, 0.80, 0.80, 0.50], dtype=np.float64
)

# Curriculum schedule constants (in env steps, matching xgoduck_race_env_cfg.py).
RACE_VEL_SCALE_START = 0.35
RACE_VEL_SCALE_END = 1.0
RACE_VEL_SCALE_START_STEP = 500 * 24
RACE_VEL_SCALE_END_STEP = 3500 * 24

_CMD_LIN_X_MIN = -0.6
_CMD_LIN_X_MAX = 1.0
_CMD_ANG_Z_MAX = 0.8

_OBS_ACTOR_DIM = 61
_OBS_CRITIC_DIM = 78
_ACTION_DIM = 14


def _quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector `v` from world frame into body frame for quaternion `q=[w,x,y,z]`."""
    w = q[0]
    qv = q[1:4]
    t = 2.0 * np.cross(qv, v)
    return v - w * t + np.cross(qv, t)


def _quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _random_small_rotation_matrix(rng: np.random.Generator, max_angle_rad: float) -> np.ndarray:
    if max_angle_rad <= 0.0:
        return np.eye(3, dtype=np.float64)
    axis = rng.normal(size=3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    axis /= norm
    angle = float(rng.uniform(0.0, max_angle_rad))
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def build_roller_model() -> tuple[mujoco.MjModel, dict[str, float]]:
    """Compile XgoDuck roller MJCF with flat ground plane and HLS1910 BAM motor mode."""
    with open(_HLS1910_JSON, "r", encoding="utf-8") as f:
        bam_params = json.load(f)

    spec = mujoco.MjSpec.from_file(str(_ROLLER_XML))
    spec.option.timestep = 0.005

    # Studio skybox, checker floor, and lights (purely visual — no physics impact).
    sky = spec.add_texture()
    sky.name = "skybox"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.42, 0.62, 0.88]
    sky.rgb2 = [0.10, 0.14, 0.22]
    sky.width = 512
    sky.height = 512

    grid_tex = spec.add_texture()
    grid_tex.name = "grid_tex"
    grid_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    grid_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    grid_tex.rgb1 = [0.24, 0.28, 0.34]
    grid_tex.rgb2 = [0.33, 0.38, 0.46]
    grid_tex.mark = mujoco.mjtMark.mjMARK_EDGE
    grid_tex.markrgb = [0.75, 0.78, 0.82]
    grid_tex.width = 512
    grid_tex.height = 512

    grid_mat = spec.add_material()
    grid_mat.name = "grid_mat"
    grid_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    grid_mat.texuniform = True
    grid_mat.texrepeat = [2.0, 2.0]
    grid_mat.reflectance = 0.08

    key_light = spec.worldbody.add_light()
    key_light.pos = [0.0, 0.0, 3.0]
    key_light.dir = [0.15, -0.25, -1.0]
    key_light.diffuse = [0.85, 0.85, 0.85]
    key_light.specular = [0.25, 0.25, 0.25]
    key_light.castshadow = True

    fill_light = spec.worldbody.add_light()
    fill_light.pos = [-2.0, 2.0, 2.0]
    fill_light.dir = [0.5, -0.5, -0.7]
    fill_light.diffuse = [0.35, 0.38, 0.42]
    fill_light.specular = [0.05, 0.05, 0.05]
    fill_light.castshadow = False

    # Add flat terrain plane matching mjlab scene.
    terrain = spec.worldbody.add_geom()
    terrain.name = "terrain"
    terrain.type = mujoco.mjtGeom.mjGEOM_PLANE
    terrain.size = [0.0, 0.0, 0.05]
    terrain.contype = 1
    terrain.conaffinity = 1
    terrain.condim = 3
    terrain.friction = [1.0, 0.005, 0.0001]
    terrain.material = "grid_mat"

    # Match V5 filament palette (DUCK_BUILD.md) on visual-only geoms.
    black_visuals = {
        "left_hip_yaw_visual",
        "right_hip_yaw_visual",
        "left_hip_roll_visual",
        "right_hip_roll_visual",
        "neck_pitch_visual",
        "left_front_tire_visual",
        "left_rear_tire_visual",
        "right_front_tire_visual",
        "right_rear_tire_visual",
    }
    orange_visuals = {"left_ankle_visual", "right_ankle_visual"}
    for geom in spec.geoms:
        if geom.name and geom.name.endswith("_visual"):
            if geom.name in black_visuals:
                geom.rgba = [0.16, 0.17, 0.19, 1.0]
            elif geom.name in orange_visuals:
                geom.rgba = [0.95, 0.42, 0.10, 1.0]
            else:
                geom.rgba = [0.93, 0.94, 0.92, 1.0]

    kt = float(bam_params["kt"])
    R = float(bam_params["R"])
    armature = float(bam_params["armature"])
    force_limit = _VIN_RANGE[1] * kt / R

    servo_set = set(SERVO_JOINT_NAMES)
    for mjact in spec.actuators:
        tgt = mjact.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name in servo_set:
            mjact.set_to_motor()
            mjact.forcelimited = True
            mjact.forcerange = (-force_limit, force_limit)
            mjact.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    for joint in spec.joints:
        if joint.name in servo_set:
            joint.armature = armature
            joint.damping = [0.0, 0.0, 0.0]
            joint.frictionloss = 0.0
            joint.solref_friction = _STIFF_SOLREF_FRICTION
            joint.solimp_friction = _STIFF_SOLIMP_FRICTION

    model = spec.compile()
    return model, bam_params


class XgoDuckRaceNativeEnv:
    """Single-instance native C MuJoCo environment for Speed Duck."""

    def __init__(
        self,
        *,
        play: bool = False,
        seed: int = 0,
        curriculum_scale: float = 1.0,
        max_episode_steps: int = 1000,
        gait: str = "free",
        warm_start: bool = False,
    ) -> None:
        if gait not in ("free", "slalom", "swizzle"):
            raise ValueError(f"Unsupported gait {gait!r}; expected 'free', 'slalom', or 'swizzle'.")
        self.play = bool(play)
        self.gait = gait
        self.warm_start = bool(warm_start)
        self.curriculum_scale = max(1e-3, float(curriculum_scale))
        self.max_episode_steps = int(max_episode_steps)
        self.rng = np.random.default_rng(seed)

        self.model, bam = build_roller_model()
        self.data = mujoco.MjData(self.model)

        self.sim_dt = float(self.model.opt.timestep)  # 0.005 s
        self.decimation = 4
        self.step_dt = self.sim_dt * self.decimation  # 0.02 s (50 Hz)

        # Unpack BAM m6 parameters into scalars for fast inner loop.
        self._kt = float(bam["kt"])
        self._R = float(bam["R"])
        self._kt_over_R = self._kt / self._R
        self._kt2_over_R = (self._kt * self._kt) / self._R
        self._error_gain = _KP_FW * _ERROR_GAIN * float(bam["error_gain_ratio"])
        self._max_vel = float(bam.get("max_velocity", 100.0))
        self._friction_base = float(bam["friction_base"])
        self._friction_stribeck = float(bam["friction_stribeck"])
        self._load_fric_mot = float(bam["load_friction_motor"])
        self._load_fric_ext = float(bam["load_friction_external"])
        self._load_fric_mot_str = float(bam["load_friction_motor_stribeck"])
        self._load_fric_ext_str = float(bam["load_friction_external_stribeck"])
        self._load_fric_mot_quad = float(bam["load_friction_motor_quad"])
        self._load_fric_ext_quad = float(bam["load_friction_external_quad"])
        self._dtheta_stribeck = float(bam["dtheta_stribeck"])
        self._alpha_stribeck = float(bam["alpha"])
        self._friction_viscous = float(bam["friction_viscous"])
        self._force_limit = _VIN_RANGE[1] * self._kt_over_R

        # Cache model indices.
        m = self.model
        servo_jids = np.array([m.joint(n).id for n in SERVO_JOINT_NAMES], dtype=np.int64)
        self.servo_qpos_idx = m.jnt_qposadr[servo_jids]
        self.servo_dof_idx = m.jnt_dofadr[servo_jids]
        self.servo_act_idx = np.array([m.actuator(n).id for n in SERVO_JOINT_NAMES], dtype=np.int64)
        self.servo_dof_set = {int(d): i for i, d in enumerate(self.servo_dof_idx)}
        self.joint_limits = m.jnt_range[servo_jids].copy()

        bl_jids = np.array(
            [m.joint(f"passive_{n}_backlash").id for n in SERVO_JOINT_NAMES], dtype=np.int64
        )
        self.bl_qpos_idx = m.jnt_qposadr[bl_jids]
        self.bl_dof_idx = m.jnt_dofadr[bl_jids]

        wheel_jids = np.array([m.joint(n).id for n in WHEEL_JOINT_NAMES], dtype=np.int64)
        self.wheel_qpos_idx = m.jnt_qposadr[wheel_jids]
        self.wheel_dof_idx = m.jnt_dofadr[wheel_jids]

        self.trunk_body_id = int(m.body("trunk_base").id)
        self.terrain_geom_id = int(m.geom("terrain").id)
        self.tire_geom_ids = np.array([m.geom(n).id for n in TIRE_GEOM_NAMES], dtype=np.int64)
        self.tire_body_ids = np.array([m.body(n).id for n in TIRE_BODY_NAMES], dtype=np.int64)
        self.left_tire_bodies = {int(self.tire_body_ids[0]), int(self.tire_body_ids[1])}
        self.right_tire_bodies = {int(self.tire_body_ids[2]), int(self.tire_body_ids[3])}
        self.tire_body_to_idx = {int(bid): i for i, bid in enumerate(self.tire_body_ids)}
        self.left_foot_site_id = int(m.site("left_foot").id)
        self.right_foot_site_id = int(m.site("right_foot").id)
        self.head_body_ids = np.array([m.body(n).id for n in HEAD_BODY_NAMES], dtype=np.int64)

        # Save nominal model arrays before DR.
        self._base_body_ipos = m.body_ipos.copy()
        self._base_body_mass = m.body_mass.copy()
        self._base_body_inertia = m.body_inertia.copy()
        self._base_dof_armature = m.dof_armature.copy()
        self._base_geom_friction = m.geom_friction.copy()
        self._base_dof_frictionloss = m.dof_frictionloss.copy()

        # Startup DR (constant across episodes, matching mjlab).
        if self.play:
            self._vin = _VIN_NOMINAL
            self._vin_drop_gain = 0.0
            self._encoder_bias = np.zeros(_ACTION_DIM, dtype=np.float64)
            self._imu_rot = np.eye(3, dtype=np.float64)
            self._mass_scale = 1.0
        else:
            self._vin = float(self.rng.uniform(*_VIN_RANGE))
            self._vin_drop_gain = float(self.rng.uniform(*_VIN_DROP_GAIN_RANGE))
            self._encoder_bias = self.rng.uniform(-0.015, 0.015, size=_ACTION_DIM)
            self._imu_rot = _random_small_rotation_matrix(self.rng, math.radians(6.0))
            self._mass_scale = float(self.rng.uniform(0.95, 1.05))
            self.model.body_mass[self.trunk_body_id] = (
                self._base_body_mass[self.trunk_body_id] * self._mass_scale
            )
            self.model.body_inertia[self.trunk_body_id] = (
                self._base_body_inertia[self.trunk_body_id] * self._mass_scale
            )

        # Per-episode buffers.
        self._friction_scale = 1.0
        self._cmd_lag = 0
        self._cmd_buf = np.tile(DEFAULT_ROLLER_JOINT_POS, (7, 1))
        self._q_target_smooth = DEFAULT_ROLLER_JOINT_POS.copy()
        self._prev_motor_torque = np.zeros(_ACTION_DIM, dtype=np.float64)
        self._prev_action = np.zeros(_ACTION_DIM, dtype=np.float64)
        self._action = np.zeros(_ACTION_DIM, dtype=np.float64)
        self._act_scale = 1.0
        self._act_ema_leg = 0.0
        self._act_ema_head = 0.0
        self._act_filt = np.zeros(_ACTION_DIM, dtype=np.float64)
        self._prev_joint_vel = np.zeros(_ACTION_DIM, dtype=np.float64)
        self._prev_ang_vel_imu = np.zeros(3, dtype=np.float64)
        self._prev_grav_imu = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._imu_delay_ang = 0
        self._imu_delay_grav = 0

        # Command state.
        self._cmd = np.zeros(3, dtype=np.float64)
        self._cmd_mode = "stand"  # stand | straight | carve | brake
        self._target_heading = 0.0
        self._heading_ref = 0.0
        self._cmd_timer = 0.0
        self._cmd_manual = False

        # Push state.
        self._push_timer = 4.0

        # Contact & reward state.
        self._foot_contact = np.zeros(2, dtype=np.float64)
        self._foot_contact_time = np.zeros(2, dtype=np.float64)
        self._foot_air_time = np.zeros(2, dtype=np.float64)
        self._foot_forces = np.zeros((2, 3), dtype=np.float64)
        self._wheel_contact = np.zeros(4, dtype=np.float64)
        self._self_collision = 0.0
        self._head_err_ema = np.zeros(4, dtype=np.float64)
        self._last_torque = np.zeros(_ACTION_DIM, dtype=np.float64)
        self._cforce_buf = np.zeros(6, dtype=np.float64)
        self._friction_buf = np.zeros(_ACTION_DIM, dtype=np.float64)
        self._obs_actor = np.zeros(_OBS_ACTOR_DIM, dtype=np.float32)
        self._obs_critic = np.zeros(_OBS_CRITIC_DIM, dtype=np.float32)
        self._world_gravity = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        self.episode_steps = 0
        self.common_step_counter = 0

    # ── Curriculum schedule ───────────────────────────────────────────────────

    def _curriculum_state(self, step: int) -> dict[str, float]:
        if self.gait == "free":
            vel_scale_end = 1.5
        elif self.gait == "slalom":
            vel_scale_end = 1.2
        else:
            vel_scale_end = RACE_VEL_SCALE_END
        if self.play:
            return {
                "vel_scale": vel_scale_end,
                "heading_hold_w": 0.0,
                "heading_track_w": 3.0,
                "standing_frac": 0.05,
                "push_scale": 0.0,
                "com_range": 0.0,
                "action_rate_w": -1.0,
                "neck_action_rate_w": -1.5,
            }
        s = float(step) / self.curriculum_scale

        if self.warm_start:
            # Warm-started policy already balances and carves at iter 0.
            if self.gait == "free":
                vp = min(1.0, max(0.0, s / (1200 * 24)))
                vel_scale = 0.85 + (vel_scale_end - 0.85) * vp
                action_rate_w, neck_action_rate_w = -0.50, -1.00
            else:
                vp = min(1.0, max(0.0, s / (1500 * 24)))
                vel_scale = 0.70 + (vel_scale_end - 0.70) * vp
                if s > 800 * 24:
                    action_rate_w, neck_action_rate_w = -1.00, -1.50
                else:
                    action_rate_w, neck_action_rate_w = -0.60, -1.00
            sp = min(1.0, max(0.0, s / (1000 * 24)))
            standing_frac = 0.10 + (0.06 - 0.10) * sp
            pp = min(1.0, max(0.0, s / (1000 * 24)))
            push_scale = 0.5 + 0.5 * pp
            com_range = 0.010 if s > 500 * 24 else 0.005
            return {
                "vel_scale": vel_scale,
                "heading_hold_w": 0.0,
                "heading_track_w": 3.0,
                "standing_frac": standing_frac,
                "push_scale": push_scale,
                "com_range": com_range,
                "action_rate_w": action_rate_w,
                "neck_action_rate_w": neck_action_rate_w,
            }

        # vel_scale: 0.35 -> vel_scale_end over 500*24 -> 3500*24
        if s <= RACE_VEL_SCALE_START_STEP:
            vel_scale = RACE_VEL_SCALE_START
        elif s >= RACE_VEL_SCALE_END_STEP:
            vel_scale = vel_scale_end
        else:
            p = (s - RACE_VEL_SCALE_START_STEP) / (
                RACE_VEL_SCALE_END_STEP - RACE_VEL_SCALE_START_STEP
            )
            vel_scale = RACE_VEL_SCALE_START + (vel_scale_end - RACE_VEL_SCALE_START) * p

        # heading_hold / heading_tracking stages
        if s > 2000 * 24:
            heading_hold_w, heading_track_w = 0.0, 3.0
        elif s > 1400 * 24:
            heading_hold_w, heading_track_w = 0.5, 1.5
        else:
            heading_hold_w, heading_track_w = 1.0, 0.0

        # standing_frac: 0.20 -> 0.06 over 2000*24
        sp = min(1.0, max(0.0, s / (2000 * 24)))
        standing_frac = 0.20 + (0.06 - 0.20) * sp

        # push_scale: 0 -> 1 over 2000*24
        push_scale = min(1.0, max(0.0, s / (2000 * 24)))

        # com_range: 0.003 -> 0.005 -> 0.010
        if s > 1000 * 24:
            com_range = 0.010
        elif s > 500 * 24:
            com_range = 0.005
        else:
            com_range = 0.003

        # action_rate_l2 / neck_action_rate_l2 gentle ramp so early exploration is net-positive.
        if self.gait in ("slalom", "free"):
            if s > 1200 * 24:
                action_rate_w, neck_action_rate_w = -0.60, -1.20
            elif s > 500 * 24:
                action_rate_w, neck_action_rate_w = -0.40, -0.80
            else:
                action_rate_w, neck_action_rate_w = -0.20, -0.40
        else:
            if s > 1200 * 24:
                action_rate_w, neck_action_rate_w = -1.00, -1.50
            elif s > 500 * 24:
                action_rate_w, neck_action_rate_w = -0.60, -1.00
            else:
                action_rate_w, neck_action_rate_w = -0.25, -0.40

        return {
            "vel_scale": vel_scale,
            "heading_hold_w": heading_hold_w,
            "heading_track_w": heading_track_w,
            "standing_frac": standing_frac,
            "push_scale": push_scale,
            "com_range": com_range,
            "action_rate_w": action_rate_w,
            "neck_action_rate_w": neck_action_rate_w,
        }

    # ── Commands ──────────────────────────────────────────────────────────────

    def set_command(self, twist: np.ndarray | tuple[float, float, float] | list[float]) -> None:
        """Manually lock the twist command [push_or_brake, 0, heading_error]."""
        self._cmd_manual = True
        self._cmd[0] = float(twist[0])
        self._cmd[1] = 0.0
        self._cmd[2] = float(twist[2])
        if abs(self._cmd[0]) < 1e-6 and abs(self._cmd[2]) < 1e-6:
            self._cmd_mode = "stand"
        elif self._cmd[0] < 0.0:
            self._cmd_mode = "brake"
        elif abs(self._cmd[2]) > 1e-6:
            self._cmd_mode = "carve"
        else:
            self._cmd_mode = "straight"
            self._heading_ref = _quat_to_yaw(self.data.qpos[3:7])

    def clear_manual_command(self) -> None:
        self._cmd_manual = False

    def _resample_command(self, standing_frac: float) -> None:
        if self._cmd_manual:
            return
        if self.rng.random() < standing_frac:
            self._cmd_mode = "stand"
            self._cmd[:] = 0.0
        else:
            u = float(self.rng.random())
            if u < 0.35:
                self._cmd_mode = "straight"
                self._cmd[0] = float(self.rng.uniform(0.20, _CMD_LIN_X_MAX))
                self._cmd[1] = 0.0
                self._cmd[2] = 0.0
            elif u < 0.80:
                self._cmd_mode = "carve"
                self._cmd[0] = float(self.rng.uniform(0.25, _CMD_LIN_X_MAX))
                self._cmd[1] = 0.0
                sign = 1.0 if self.rng.random() < 0.5 else -1.0
                self._cmd[2] = sign * float(self.rng.uniform(1e-5, _CMD_ANG_Z_MAX))
            else:
                self._cmd_mode = "brake"
                self._cmd[0] = -float(self.rng.uniform(0.15, -_CMD_LIN_X_MIN))
                self._cmd[1] = 0.0
                self._cmd[2] = 0.0
        yaw = _quat_to_yaw(self.data.qpos[3:7])
        self._heading_ref = yaw
        self._target_heading = yaw + self._cmd[2]
        self._cmd_timer = float(self.rng.uniform(4.0, 8.0))

    def _update_command(self) -> None:
        if self._cmd_manual:
            return
        if self._cmd_mode == "carve":
            yaw = _quat_to_yaw(self.data.qpos[3:7])
            err = _wrap_to_pi(self._target_heading - yaw)
            self._cmd[2] = max(-_CMD_ANG_Z_MAX, min(_CMD_ANG_Z_MAX, err))
        else:
            self._cmd[2] = 0.0
            if self._cmd_mode == "stand":
                self._cmd[0] = 0.0

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, *, common_step_counter: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if common_step_counter is not None:
            self.common_step_counter = int(common_step_counter)
        cur = self._curriculum_state(self.common_step_counter)

        mujoco.mj_resetData(self.model, self.data)

        # Apply per-episode DR.
        if self.play:
            self._friction_scale = 1.0
            self._cmd_lag = 0
            self.model.dof_armature[:] = self._base_dof_armature
            self.model.dof_frictionloss[self.wheel_dof_idx] = 0.001
            self.model.geom_friction[self.tire_geom_ids, 0] = 1.0
            self.model.body_ipos[:] = self._base_body_ipos
            yaw = 0.0
            q_init = DEFAULT_ROLLER_JOINT_POS.copy()
            self._imu_delay_ang = 0
            self._imu_delay_grav = 0
        else:
            self._friction_scale = float(self.rng.uniform(0.9, 1.3))
            self._cmd_lag = int(self.rng.integers(0, 7))
            arm_scale = self.rng.uniform(0.9, 1.1, size=_ACTION_DIM)
            self.model.dof_armature[self.servo_dof_idx] = (
                self._base_dof_armature[self.servo_dof_idx] * arm_scale
            )
            self.model.dof_frictionloss[self.wheel_dof_idx] = self.rng.uniform(
                0.0008, 0.0012, size=4
            )
            tire_mu = float(self.rng.uniform(0.4, 2.0))
            self.model.geom_friction[self.tire_geom_ids, 0] = tire_mu

            com_r = cur["com_range"]
            self.model.body_ipos[self.trunk_body_id] = (
                self._base_body_ipos[self.trunk_body_id]
                + self.rng.uniform(-com_r, com_r, size=3)
            )
            for bid in self.head_body_ids:
                self.model.body_ipos[bid] = (
                    self._base_body_ipos[bid] + self.rng.uniform(-com_r, com_r, size=3)
                )
            yaw = float(self.rng.uniform(-math.pi, math.pi))
            q_init = DEFAULT_ROLLER_JOINT_POS + self.rng.uniform(-0.05, 0.05, size=_ACTION_DIM)
            q_init = np.clip(q_init, self.joint_limits[:, 0], self.joint_limits[:, 1])
            self._imu_delay_ang = int(self.rng.integers(0, 2))
            self._imu_delay_grav = int(self.rng.integers(0, 2))

        if self.play or self.gait != "free":
            self._act_scale = 1.0
            self._act_ema_leg = 0.0
            self._act_ema_head = 0.0
        else:
            self._act_scale = float(self.rng.uniform(0.65, 1.05))
            self._act_ema_leg = float(self.rng.uniform(0.0, 0.35))
            self._act_ema_head = min(0.50, self._act_ema_leg * 1.25)

        mujoco.mj_setConst(self.model, self.data)

        # Spawn pose.
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = STAND_Z
        self.data.qpos[3] = math.cos(0.5 * yaw)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = math.sin(0.5 * yaw)
        self.data.qpos[self.servo_qpos_idx] = q_init
        self.data.qpos[self.bl_qpos_idx] = 0.0
        self.data.qpos[self.wheel_qpos_idx] = 0.0
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # Reset buffers.
        self._cmd_buf[:] = q_init
        self._q_target_smooth[:] = q_init
        self._prev_motor_torque.fill(0.0)
        self._last_torque.fill(0.0)
        self._prev_action.fill(0.0)
        self._action.fill(0.0)
        self._act_filt.fill(0.0)
        self._prev_joint_vel.fill(0.0)
        self._head_err_ema.fill(0.0)
        self._foot_contact.fill(0.0)
        self._foot_contact_time.fill(0.0)
        self._foot_air_time.fill(0.0)
        self._foot_forces.fill(0.0)
        self._wheel_contact.fill(0.0)
        self._self_collision = 0.0
        self._heading_ref = yaw
        self._push_timer = float(self.rng.uniform(3.0, 6.0))
        self.episode_steps = 0

        self._resample_command(cur["standing_frac"])
        self._update_contacts(self.step_dt)
        self._compute_observations()
        self._prev_ang_vel_imu[:] = self._obs_actor[0:3]
        self._prev_grav_imu[:] = self._obs_actor[3:6]
        return self._obs_actor.copy(), self._obs_critic.copy()

    # ── Physics substep with HLS1910 BAM m6 + backlash encoder ───────────────

    def _bam_substep(self, q_cmd: np.ndarray) -> None:
        # Push command into delay ring buffer and read lagged command.
        self._cmd_buf[1:] = self._cmd_buf[:-1]
        self._cmd_buf[0] = q_cmd
        q_delayed = self._cmd_buf[self._cmd_lag]

        # Encoder-through-backlash position feedback; rotor-side velocity.
        q_enc = self.data.qpos[self.servo_qpos_idx] + self.data.qpos[self.bl_qpos_idx]
        dq = self.data.qvel[self.servo_dof_idx]

        # Battery voltage sag.
        vin = self._vin
        if self._vin_drop_gain > 0.0:
            vin = max(_VIN_MIN, vin - self._vin_drop_gain * float(np.abs(self._prev_motor_torque).sum()))

        # STS3215 goal slew + firmware P law + DC motor back-EMF.
        max_step = self._max_vel * self.sim_dt
        self._q_target_smooth = np.clip(
            q_delayed, self._q_target_smooth - max_step, self._q_target_smooth + max_step
        )
        duty = np.clip((self._q_target_smooth - q_enc) * self._error_gain, -_MAX_PWM, _MAX_PWM)
        volts = vin * duty
        torque = volts * self._kt_over_R - dq * self._kt2_over_R
        torque = np.clip(torque, -self._force_limit, self._force_limit)

        # Strip our own DOF-friction constraint force out of qfrc_constraint.
        qfrc_fric = self._friction_buf
        qfrc_fric.fill(0.0)
        nefc = int(self.data.nefc)
        if nefc > 0:
            efc_type = self.data.efc_type[:nefc]
            efc_id = self.data.efc_id[:nefc]
            efc_force = self.data.efc_force[:nefc]
            mask = efc_type == _FRICTION_DOF_TYPE
            if mask.any():
                dof_map = self.servo_dof_set
                for d_id, f_val in zip(efc_id[mask], efc_force[mask]):
                    idx = dof_map.get(int(d_id))
                    if idx is not None:
                        qfrc_fric[idx] += float(f_val)

        sdof = self.servo_dof_idx
        ext_tau = -self.data.qfrc_bias[sdof] + self.data.qfrc_constraint[sdof] - qfrc_fric
        prev_act_tau = self.data.qfrc_actuator[sdof]

        # BAM m6 friction budget.
        abs_dq = np.abs(dq)
        stribeck = np.exp(-np.power(abs_dq / self._dtheta_stribeck, self._alpha_stribeck))

        gb_tau = np.abs(ext_tau * self._load_fric_ext - prev_act_tau * self._load_fric_mot)
        gb_tau_str = np.abs(
            ext_tau * self._load_fric_ext_str - prev_act_tau * self._load_fric_mot_str
        )
        abs_ext = np.abs(ext_tau)
        abs_mot = np.abs(prev_act_tau)
        drive_mask = (abs_mot > abs_ext).astype(np.float64)
        quad = (
            drive_mask * self._load_fric_ext_quad * (abs_ext * abs_ext)
            + (1.0 - drive_mask) * self._load_fric_mot_quad * (abs_mot * abs_mot)
        )
        frictionloss = (
            self._friction_base
            + stribeck * self._friction_stribeck
            + gb_tau
            + stribeck * gb_tau_str
            + stribeck * quad
        ) * self._friction_scale

        self.model.dof_frictionloss[sdof] = frictionloss
        self.model.dof_damping[sdof] = self._friction_viscous
        self.data.ctrl[self.servo_act_idx] = torque
        self._prev_motor_torque[:] = torque
        self._last_torque[:] = torque

        mujoco.mj_step(self.model, self.data)

    # ── Contacts ──────────────────────────────────────────────────────────────

    def _update_contacts(self, dt: float) -> None:
        self._foot_contact.fill(0.0)
        self._foot_forces.fill(0.0)
        self._wheel_contact.fill(0.0)
        self._self_collision = 0.0

        d = self.data
        m = self.model
        terrain_id = self.terrain_geom_id
        cbuf = self._cforce_buf
        for ci in range(int(d.ncon)):
            c = d.contact[ci]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if g1 == terrain_id or g2 == terrain_id:
                other = g2 if g1 == terrain_id else g1
                bid = int(m.geom_bodyid[other])
                if bid in self.left_tire_bodies:
                    self._foot_contact[0] = 1.0
                    slot = 0
                elif bid in self.right_tire_bodies:
                    self._foot_contact[1] = 1.0
                    slot = 1
                else:
                    continue
                t_idx = self.tire_body_to_idx[bid]
                self._wheel_contact[t_idx] = 1.0
                mujoco.mj_contactForce(m, d, ci, cbuf)
                frame = c.frame.reshape(3, 3)
                # cbuf[:3] is force in contact frame; rows of frame are axes in world frame.
                fw = cbuf[0] * frame[0] + cbuf[1] * frame[1] + cbuf[2] * frame[2]
                sign = -1.0 if g1 == terrain_id else 1.0
                self._foot_forces[slot] += sign * fw
            else:
                self._self_collision += 1.0

        for i in range(2):
            if self._foot_contact[i] > 0.0:
                self._foot_contact_time[i] += dt
                self._foot_air_time[i] = 0.0
            else:
                self._foot_air_time[i] += dt
                self._foot_contact_time[i] = 0.0

    # ── Observations ──────────────────────────────────────────────────────────

    def _compute_observations(self) -> None:
        d = self.data
        quat = d.qpos[3:7]
        lin_vel_w = d.qvel[0:3]
        ang_vel_b = d.qvel[3:6]
        lin_vel_b = _quat_rotate_inverse(quat, lin_vel_w)
        grav_b = _quat_rotate_inverse(quat, self._world_gravity)

        q_main = d.qpos[self.servo_qpos_idx]
        q_bl = d.qpos[self.bl_qpos_idx]
        dq_main = d.qvel[self.servo_dof_idx]
        dq_bl = d.qvel[self.bl_dof_idx]

        q_rel_clean = (q_main + q_bl) - DEFAULT_ROLLER_JOINT_POS
        dq_clean = dq_main + dq_bl
        wheel_vel = d.qvel[self.wheel_dof_idx]

        # Critic (78D, noise-free).
        oc = self._obs_critic
        oc[0:3] = lin_vel_b
        oc[3:6] = ang_vel_b
        oc[6:9] = grav_b
        oc[9:23] = q_rel_clean
        oc[23:37] = dq_clean
        oc[37:51] = self._action
        oc[51:54] = self._cmd
        oc[54:56] = self._foot_air_time
        oc[56:58] = self._foot_contact
        oc[58:64] = self._foot_forces.reshape(6)
        oc[64:68] = wheel_vel
        oc[68:78] = 0.0
        np.nan_to_num(oc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # Actor (61D, noisy when play=False).
        if self.play:
            av_obs = ang_vel_b
            g_obs = grav_b
            q_obs = q_rel_clean
            dq_obs = dq_clean
        else:
            av_raw = self._imu_rot @ ang_vel_b + self.rng.uniform(
                -math.radians(10.0), math.radians(10.0), size=3
            )
            g_raw = self._imu_rot @ grav_b + self.rng.uniform(-0.03, 0.03, size=3)
            av_obs = self._prev_ang_vel_imu if self._imu_delay_ang else av_raw
            g_obs = self._prev_grav_imu if self._imu_delay_grav else g_raw
            self._prev_ang_vel_imu[:] = av_raw
            self._prev_grav_imu[:] = g_raw

            q_obs = (
                q_rel_clean
                + self._encoder_bias
                + self.rng.uniform(-math.radians(1.0), math.radians(1.0), size=_ACTION_DIM)
            )
            # 1-step lag on joint_vel matching mjlab rollers cfg.
            dq_obs = self._prev_joint_vel + self.rng.uniform(-0.25, 0.25, size=_ACTION_DIM)
            self._prev_joint_vel[:] = dq_clean

        oa = self._obs_actor
        oa[0:3] = av_obs
        oa[3:6] = g_obs
        oa[6:20] = q_obs
        oa[20:34] = dq_obs
        oa[34:48] = self._action
        oa[48:51] = self._cmd
        oa[51:61] = 0.0
        np.nan_to_num(oa, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(
        self,
        action: np.ndarray,
        *,
        common_step_counter: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, bool, bool, dict[str, Any]]:
        if common_step_counter is not None:
            self.common_step_counter = int(common_step_counter)
        else:
            self.common_step_counter += 1

        cur = self._curriculum_state(self.common_step_counter)
        act = np.asarray(action, dtype=np.float64).reshape(_ACTION_DIM)
        self._prev_action[:] = self._action
        self._action[:] = act

        if self._act_ema_leg > 0.0 or self._act_ema_head > 0.0:
            al = self._act_ema_leg
            ah = self._act_ema_head
            self._act_filt[_LEG_INDICES] = al * self._act_filt[_LEG_INDICES] + (1.0 - al) * act[_LEG_INDICES]
            self._act_filt[_NECK_INDICES] = ah * self._act_filt[_NECK_INDICES] + (1.0 - ah) * act[_NECK_INDICES]
        else:
            self._act_filt[:] = act
        q_cmd = DEFAULT_ROLLER_JOINT_POS + self._act_scale * self._act_filt

        # Optional interval velocity push (bump robustness).
        if not self.play and cur["push_scale"] > 0.0:
            self._push_timer -= self.step_dt
            if self._push_timer <= 0.0:
                ps = cur["push_scale"]
                self.data.qvel[0] += float(self.rng.uniform(-0.35 * ps, 0.35 * ps))
                self.data.qvel[1] += float(self.rng.uniform(-0.35 * ps, 0.35 * ps))
                max_ang = math.radians(20.0) * ps
                self.data.qvel[3] += float(self.rng.uniform(-max_ang, max_ang))
                self.data.qvel[4] += float(self.rng.uniform(-max_ang, max_ang))
                self.data.qvel[5] += float(self.rng.uniform(-max_ang, max_ang))
                self._push_timer = float(self.rng.uniform(3.0, 6.0))

        # 4 physics substeps @ 5 ms.
        for _ in range(self.decimation):
            self._bam_substep(q_cmd)

        self.episode_steps += 1

        # Update command timer & relative heading error.
        if not self._cmd_manual:
            self._cmd_timer -= self.step_dt
            if self._cmd_timer <= 0.0:
                self._resample_command(cur["standing_frac"])
        self._update_command()
        self._update_contacts(self.step_dt)

        # Check NaN state first.
        nan_state = not (
            np.isfinite(self.data.qpos).all()
            and np.isfinite(self.data.qvel).all()
            and np.isfinite(self.data.ctrl).all()
        )
        if nan_state:
            reward = 0.0
            terminated = True
            truncated = False
            self._obs_actor.fill(0.0)
            self._obs_critic.fill(0.0)
            info = {
                "forward_speed": 0.0,
                "wheel_speed_mps": 0.0,
                "peak_hip_torque": 0.0,
                "rms_hip_torque": 0.0,
                "vel_scale": cur["vel_scale"],
                "slalom_parallel": 0.0,
                "slalom_par_err": 0.0,
                "fall": True,
                "nan_state": True,
            }
            return self._obs_actor.copy(), self._obs_critic.copy(), reward, terminated, truncated, info

        # Terminations matching mjlab race env.
        quat = self.data.qpos[3:7]
        grav_b = _quat_rotate_inverse(quat, self._world_gravity)
        trunk_z = float(self.data.qpos[2])
        fell_over = bool(grav_b[2] > -0.342 or trunk_z < 0.06)

        reward, metrics = self._compute_reward(cur, q_cmd, fell_over=fell_over)

        terminated = fell_over
        truncated = bool(not terminated and self.episode_steps >= self.max_episode_steps)

        self._compute_observations()
        metrics["fall"] = fell_over
        metrics["nan_state"] = False
        return (
            self._obs_actor.copy(),
            self._obs_critic.copy(),
            float(reward),
            terminated,
            truncated,
            metrics,
        )

    # ── Rewards (all 22 terms matching xgoduck_race_env_cfg.py) ──────────────

    def _compute_reward(
        self, cur: dict[str, float], q_cmd: np.ndarray, *, fell_over: bool = False
    ) -> tuple[float, dict[str, float]]:
        d = self.data
        m = self.model
        quat = d.qpos[3:7]
        trunk_z = float(d.qpos[2])
        lin_vel_b = _quat_rotate_inverse(quat, d.qvel[0:3])
        ang_vel_w = d.qvel[3:6]  # body-frame for freejoint; convert if needed
        grav_b = _quat_rotate_inverse(quat, self._world_gravity)

        cmd_x = float(self._cmd[0])
        cmd_z = float(self._cmd[2])
        vel_scale = cur["vel_scale"]

        q_main = d.qpos[self.servo_qpos_idx]
        q_bl = d.qpos[self.bl_qpos_idx]
        q_meas = q_main + q_bl
        wheel_omega = float(np.mean(d.qvel[self.wheel_dof_idx]))
        wheel_speed_mps = wheel_omega * WHEEL_RADIUS
        fwd_speed = float(lin_vel_b[0])

        # 1. wheel_speed (weight 14.0 free / 12.0 others, bidirectional=False)
        omega_scale = vel_scale / WHEEL_RADIUS
        push_pos = max(0.0, cmd_x)
        wheel_w = 14.0 if self.gait == "free" else 12.0
        r_wheel = wheel_w * push_pos * math.tanh(max(0.0, wheel_omega) / omega_scale)

        # 2. body_speed (weight 10.0 free / 8.0 others, contact & rolling-gated)
        n_feet = float(self._foot_contact[0] > 0.0) + float(self._foot_contact[1] > 0.0)
        rolling_speed = min(max(0.0, fwd_speed), max(0.0, wheel_speed_mps) + 0.15)
        body_w = 10.0 if self.gait == "free" else 8.0
        r_body = (
            body_w
            * push_pos
            * (1.0 if n_feet >= 1.0 else 0.0)
            * math.tanh(rolling_speed / vel_scale)
        )

        # 3. braking (weight 3.0, squared xy speed so reversing cannot cheat)
        brake_str = max(0.0, -cmd_x)
        speed_sq_xy = float(lin_vel_b[0] ** 2 + lin_vel_b[1] ** 2)
        r_brake = 3.0 * brake_str * math.exp(-speed_sq_xy / (0.25 * 0.25))

        # 4. forward_lean (weight 2.0, target_pitch=0.30, std=0.12)
        r_lean = 2.0 * push_pos * math.exp(-((float(grav_b[0]) - 0.30) ** 2) / (0.12 * 0.12))

        # 5. upright (weight 1.5, std=sqrt(0.20) matching mjlab default)
        r_upright = 1.5 * math.exp(-float(grav_b[0] ** 2 + grav_b[1] ** 2) / 0.20)

        # 6. pose (weight 1.0 slalom / 2.0 swizzle, leg joints only)
        speed_mag = math.hypot(cmd_x, cmd_z)
        if speed_mag < 0.01:
            std_leg = _STD_STANDING_LEG
        elif speed_mag > 0.5:
            std_leg = _STD_RUNNING_LEG
        else:
            std_leg = _STD_WALKING_LEG
        leg_err = q_meas[_LEG_INDICES] - DEFAULT_ROLLER_JOINT_POS[_LEG_INDICES]
        pose_w = 1.0 if self.gait in ("slalom", "free") else 2.0
        r_pose = pose_w * math.exp(-float(np.mean((leg_err / std_leg) ** 2)))

        # 7. com_height_target (weight 1.2, [STAND_Z-0.030, STAND_Z+0.005])
        h_lo = STAND_Z - 0.030
        h_hi = STAND_Z + 0.005
        if trunk_z < h_lo:
            r_height = -((trunk_z - h_lo) ** 2)
        elif trunk_z > h_hi:
            r_height = -((trunk_z - h_hi) ** 2)
        else:
            r_height = 1.0
        r_height *= 1.2

        # 8. Gait style: carve-aware symmetry (swizzle) vs parallel-gated S-carve (slalom).
        q_ly, q_lr = float(q_main[0]), float(q_main[1])
        q_ry, q_rr = float(q_main[9]), float(q_main[10])
        yaw_prod = q_ly * q_ry
        roll_prod = q_lr * q_rr
        slalom_parallel = yaw_prod + roll_prod
        par_sq = (q_ly - q_ry) ** 2 + (q_lr - q_rr) ** 2
        par_err = 0.5 * (abs(q_ly - q_ry) + abs(q_lr - q_rr))
        if self.gait == "free":
            r_sym = 0.0
            r_slalom = 0.0
            four_w = 0.20
        elif self.gait == "slalom":
            r_sym = 0.0
            if push_pos > 0.0:
                par_gate = math.exp(-par_sq / (0.25 * 0.25))
                r_wheel *= par_gate
                r_body *= par_gate
                r_slalom = -4.0 * push_pos * par_err
            else:
                r_slalom = 0.0
            four_w = 0.15
        else:
            sym = -float(np.mean(np.abs(q_main[_LEFT_LEG_IDX] + q_main[_RIGHT_LEG_IDX])))
            straight_gate = math.exp(-(cmd_z * cmd_z) / (0.25 * 0.25))
            r_sym = 2.0 * sym * straight_gate
            r_slalom = 0.0
            four_w = 0.3

        # 9. grounded (weight 1.0, both blades down scaled by |cmd_x|)
        r_grounded = 1.0 * (1.0 if n_feet >= 2.0 else 0.0) * abs(cmd_x)

        # 10. four_wheels_grounded (softened for slalom edging)
        r_four_wheels = four_w * (1.0 if float(np.sum(self._wheel_contact)) >= 4.0 else 0.0)

        # 11. feet_flat (weight -0.8 slalom / -2.0 swizzle, stance-gated)
        flat_cost = 0.0
        for fi, sid in enumerate((self.left_foot_site_id, self.right_foot_site_id)):
            if self._foot_contact_time[fi] > 0.0:
                xmat = d.site_xmat[sid].reshape(3, 3)
                # Gravity in site frame = xmat^T @ [0, 0, -1] = -row 2 of xmat
                g_site_xy2 = float(xmat[2, 0] ** 2 + xmat[2, 1] ** 2)
                flat_cost += g_site_xy2
        feet_flat_w = -1.0 if self.gait == "free" else (-0.8 if self.gait == "slalom" else -2.0)
        r_feet_flat = feet_flat_w * flat_cost

        # 12. heading_hold (wider tolerance in slalom so S-waves aren't punished)
        yaw = _quat_to_yaw(quat)
        herr_hold = _wrap_to_pi(yaw - self._heading_ref)
        min_straight_hold = 1.5 if self.gait == "slalom" else 1.0
        head_hold_std = 0.55 if self.gait == "slalom" else 0.40
        head_hold_w = (
            max(cur["heading_hold_w"], min_straight_hold)
            if self._cmd_mode == "straight"
            else cur["heading_hold_w"]
        )
        r_head_hold = head_hold_w * math.exp(-(herr_hold * herr_hold) / (head_hold_std * head_hold_std))

        # 13. heading_tracking (curriculum weight, std=0.45)
        r_head_track = cur["heading_track_w"] * math.exp(-(cmd_z * cmd_z) / (0.45 * 0.45))

        # 14. head_pose_tracking (weight 1.0, cmd=0)
        neck_err = q_meas[_NECK_INDICES] - DEFAULT_ROLLER_JOINT_POS[_NECK_INDICES]
        r_head_pos = 1.0 * float(np.mean(np.exp(-((neck_err / 0.5) ** 2))))

        # 15. head_pose_bias (weight 3.0, tau_s=1.0; mdp returns -mean(|EMA|))
        alpha_ema = self.step_dt / (1.0 + self.step_dt)
        self._head_err_ema += alpha_ema * (neck_err - self._head_err_ema)
        r_head_bias = -3.0 * float(np.mean(np.abs(self._head_err_ema)))

        # 16. action_rate_l2 (curriculum ramped)
        d_act = self._action - self._prev_action
        r_act_rate = cur["action_rate_w"] * float(np.sum(d_act * d_act))

        # 17. neck_action_rate_l2 (curriculum ramped)
        d_neck = d_act[_NECK_INDICES]
        r_neck_rate = cur["neck_action_rate_w"] * float(np.sum(d_neck * d_neck))

        # 18. joint_torques_l2 (weight -0.005)
        tau = self._last_torque
        r_tau = -0.005 * float(np.sum(tau * tau))

        # 19. body_ang_vel (weight -0.08, roll/pitch rate squared)
        r_ang_vel = -0.08 * float(ang_vel_w[0] ** 2 + ang_vel_w[1] ** 2)

        # 20. angular_momentum (weight -0.02, approximated by trunk angular momentum norm^2)
        ang_mom = d.subtree_angmom[self.trunk_body_id]
        r_ang_mom = -0.02 * float(np.sum(ang_mom * ang_mom))

        # 21. self_collisions (weight -1.0)
        r_self_col = -1.0 * self._self_collision

        # 22. action_over_limit (weight -0.5, overshoot=0.3)
        lo = self.joint_limits[:, 0] - 0.3
        hi = self.joint_limits[:, 1] + 0.3
        over = np.maximum(0.0, q_cmd - hi) + np.maximum(0.0, lo - q_cmd)
        r_over = -0.5 * float(np.sum(over))

        # 23. alive bonus (+2.0/s while upright, killing the suicide optimum)
        r_alive = 0.0 if fell_over else 2.0

        total_rate = (
            r_wheel
            + r_body
            + r_brake
            + r_lean
            + r_upright
            + r_pose
            + r_height
            + r_sym
            + r_slalom
            + r_grounded
            + r_four_wheels
            + r_feet_flat
            + r_head_hold
            + r_head_track
            + r_head_pos
            + r_head_bias
            + r_act_rate
            + r_neck_rate
            + r_tau
            + r_ang_vel
            + r_ang_mom
            + r_self_col
            + r_over
            + r_alive
        )
        # Scale by step_dt matching mjlab's RewardManager.compute(dt).
        reward = total_rate * self.step_dt
        if fell_over:
            reward -= 5.0
        if not math.isfinite(reward):
            reward = 0.0

        hip_tau = tau[_HIP_INDICES]
        metrics = {
            "forward_speed": fwd_speed,
            "wheel_speed_mps": wheel_speed_mps,
            "peak_hip_torque": float(np.max(np.abs(hip_tau))),
            "rms_hip_torque": float(np.sqrt(np.mean(hip_tau * hip_tau))),
            "vel_scale": vel_scale,
            "r_wheel": r_wheel * self.step_dt,
            "r_body": r_body * self.step_dt,
            "r_brake": r_brake * self.step_dt,
            "r_lean": r_lean * self.step_dt,
            "r_slalom": r_slalom * self.step_dt,
            "slalom_parallel": slalom_parallel,
            "slalom_par_err": par_err,
            "r_head_track": r_head_track * self.step_dt,
        }
        return reward, metrics
