"""Standardized Speed Duck ONNX benchmark (and optional MuJoCo viewer).

Compares one or more `.onnx` policies on:
  1. Straight Sprint (cmd=[1.0, 0, 0], 6 s)
  2. Carve Left / Right (cmd=[0.8, 0, ±0.6], 6 s each)
  3. Sprint -> Active Brake ([0.8, 0, 0] 3 s -> [-0.6, 0, 0] 2 s)

Example:
    uv run python scripts/native_race/eval_bench.py \
        --compare-stock \
        --onnx logs/rsl_rl/xgoduck_race_native/<run>/policy.onnx
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from mjlab_microduck.native_race import (
    DEFAULT_ROLLER_JOINT_POS,
    XgoDuckRaceNativeEnv,
)
from mjlab_microduck.native_race.env import _quat_rotate_inverse, _quat_to_yaw, _wrap_to_pi

STOCK_ROLLER_ONNX = Path(
    "/Users/mofe/dev/microduck/xgoduck_runtime_arduino/python/xgoduck_roller.onnx"
)


class OnnxPolicyRunner:
    def __init__(
        self,
        onnx_path: Path,
        *,
        use_model_home: bool = True,
        action_scale: float = 1.0,
        leg_alpha: float = 0.0,
        head_alpha: float = 0.0,
    ) -> None:
        self.path = onnx_path
        self.action_scale = float(action_scale)
        self.leg_alpha = float(leg_alpha)
        self.head_alpha = float(head_alpha)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.inp_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

        meta = self.sess.get_modelmeta().custom_metadata_map
        self.home_pos = DEFAULT_ROLLER_JOINT_POS.copy()
        if use_model_home and "default_joint_pos" in meta:
            vals = np.array([float(v) for v in meta["default_joint_pos"].split(",")], dtype=np.float64)
            if vals.shape == (14,) and np.isfinite(vals).all():
                self.home_pos = vals

        self.prev_action = np.zeros(14, dtype=np.float32)
        self.filt_action = np.zeros(14, dtype=np.float32)

    def reset(self) -> None:
        self.prev_action.fill(0.0)
        self.filt_action.fill(0.0)

    def act(self, env: XgoDuckRaceNativeEnv, twist: np.ndarray) -> np.ndarray:
        """Build 61D obs matching policy's home pose and return action relative to env home."""
        d = env.data
        quat = d.qpos[3:7]
        grav_b = _quat_rotate_inverse(quat, env._world_gravity)
        ang_vel_b = d.qvel[3:6]
        q_meas = d.qpos[env.servo_qpos_idx] + d.qpos[env.bl_qpos_idx]
        dq_meas = d.qvel[env.servo_dof_idx] + d.qvel[env.bl_dof_idx]

        obs = np.zeros((1, 61), dtype=np.float32)
        obs[0, 0:3] = ang_vel_b
        obs[0, 3:6] = grav_b
        obs[0, 6:20] = q_meas - self.home_pos
        obs[0, 20:34] = dq_meas
        obs[0, 34:48] = self.prev_action
        obs[0, 48:51] = twist

        raw = self.sess.run([self.out_name], {self.inp_name: obs})[0].reshape(14).astype(np.float32)
        self.prev_action[:] = raw

        for sl, alpha in (
            (slice(0, 5), self.leg_alpha),
            (slice(5, 9), self.head_alpha),
            (slice(9, 14), self.leg_alpha),
        ):
            self.filt_action[sl] = alpha * self.filt_action[sl] + (1.0 - alpha) * raw[sl]

        # Convert target from policy's home_pos frame into env's DEFAULT_ROLLER_JOINT_POS frame.
        q_target = self.home_pos + self.action_scale * self.filt_action.astype(np.float64)
        return q_target - DEFAULT_ROLLER_JOINT_POS


def _run_sprint(env: XgoDuckRaceNativeEnv, pol: OnnxPolicyRunner) -> dict:
    env.reset(common_step_counter=10_000_000)
    pol.reset()
    twist = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    env.set_command(twist)

    speeds, peak_taus, rms_taus, parallels, par_errs = [], [], [], [], []
    peak_speed = -1e9
    fell = False
    for step in range(300):  # 6 s @ 50 Hz
        act = pol.act(env, twist)
        _, _, _, term, _, info = env.step(act)
        if step >= 150:  # last 3 s
            speeds.append(info["forward_speed"])
            qpos = env.data.qpos
            idx = env.servo_qpos_idx
            q_ly, q_lr = float(qpos[idx[0]]), float(qpos[idx[1]])
            q_ry, q_rr = float(qpos[idx[9]]), float(qpos[idx[10]])
            parallels.append(q_ly * q_ry + q_lr * q_rr)
            par_errs.append(0.5 * (abs(q_ly - q_ry) + abs(q_lr - q_rr)))
        peak_speed = max(peak_speed, info["forward_speed"])
        peak_taus.append(info["peak_hip_torque"])
        rms_taus.append(info["rms_hip_torque"])
        if term:
            fell = True
            break
    return {
        "sprint_mean": float(np.mean(speeds)) if speeds else 0.0,
        "sprint_peak": float(peak_speed),
        "sprint_rms_tau": float(np.mean(rms_taus)) if rms_taus else 0.0,
        "sprint_peak_tau": float(np.max(peak_taus)) if peak_taus else 0.0,
        "sprint_parallel": float(np.mean(parallels)) if parallels else 0.0,
        "sprint_par_err": float(np.mean(par_errs)) if par_errs else 0.0,
        "sprint_fall": fell,
    }


def _run_carve(env: XgoDuckRaceNativeEnv, pol: OnnxPolicyRunner, heading_cmd: float) -> dict:
    env.reset(common_step_counter=10_000_000)
    pol.reset()
    twist = np.array([0.8, 0.0, heading_cmd], dtype=np.float32)
    env.set_command(twist)

    prev_yaw = _quat_to_yaw(env.data.qpos[3:7])
    yaw_accum = 0.0
    speeds = []
    fell = False
    for step in range(300):  # 6 s
        act = pol.act(env, twist)
        _, _, _, term, _, info = env.step(act)
        yaw = _quat_to_yaw(env.data.qpos[3:7])
        yaw_accum += _wrap_to_pi(yaw - prev_yaw)
        prev_yaw = yaw
        if step >= 50:
            speeds.append(info["forward_speed"])
        if term:
            fell = True
            break
    return {
        "speed": float(np.mean(speeds)) if speeds else 0.0,
        "yaw_deg": math.degrees(abs(yaw_accum)),
        "fall": fell,
    }


def _run_brake(env: XgoDuckRaceNativeEnv, pol: OnnxPolicyRunner) -> dict:
    env.reset(common_step_counter=10_000_000)
    pol.reset()
    twist_go = np.array([0.8, 0.0, 0.0], dtype=np.float32)
    twist_bk = np.array([-0.6, 0.0, 0.0], dtype=np.float32)
    env.set_command(twist_go)

    fell = False
    for _ in range(150):  # 3 s sprint
        act = pol.act(env, twist_go)
        _, _, _, term, _, info = env.step(act)
        if term:
            fell = True
            break

    entry_speed = info["forward_speed"]
    start_xy = env.data.qpos[0:2].copy()
    speed_1s = entry_speed
    brake_dist = 0.0
    if not fell:
        env.set_command(twist_bk)
        for step in range(100):  # 2 s brake
            act = pol.act(env, twist_bk)
            _, _, _, term, _, info = env.step(act)
            if step == 49:
                speed_1s = info["forward_speed"]
            if term:
                fell = True
                break
        brake_dist = float(np.linalg.norm(env.data.qpos[0:2] - start_xy))

    return {
        "brake_entry": float(entry_speed),
        "brake_1s": float(speed_1s),
        "brake_dist": brake_dist,
        "brake_fall": fell,
    }


def _view_policy(env: XgoDuckRaceNativeEnv, pol: OnnxPolicyRunner, twist: np.ndarray) -> None:
    import mujoco
    import mujoco.viewer

    env.reset(common_step_counter=10_000_000)
    pol.reset()
    env.set_command(twist)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.trunk_body_id
        viewer.cam.distance = 0.85
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 135.0
        while viewer.is_running():
            t0 = time.perf_counter()
            act = pol.act(env, twist)
            _, _, _, term, _, _ = env.step(act)
            if term:
                env.reset(common_step_counter=10_000_000)
                pol.reset()
            viewer.sync()
            dt = env.step_dt - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


DEFAULT_LOG_ROOT = Path("logs") / "rsl_rl" / "xgoduck_race_native"
WATCH_MODES = (
    ("sprint", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
    ("carve_L", np.array([0.8, 0.0, +0.6], dtype=np.float32)),
    ("carve_R", np.array([0.8, 0.0, -0.6], dtype=np.float32)),
    ("brake", np.array([-0.6, 0.0, 0.0], dtype=np.float32)),
)


def _resolve_watch_dir(target: str) -> Path | None:
    if target != "AUTO":
        return Path(target)
    latest_file = DEFAULT_LOG_ROOT / "LATEST_RUN.txt"
    if latest_file.is_file():
        candidate = Path(latest_file.read_text(encoding="utf-8").strip())
        if candidate.exists():
            return candidate
    if DEFAULT_LOG_ROOT.is_dir():
        subdirs = [p for p in DEFAULT_LOG_ROOT.iterdir() if p.is_dir()]
        if subdirs:
            return max(subdirs, key=lambda p: p.stat().st_mtime)
    return None


def _find_latest_onnx(watch_dir: Path | None) -> Path | None:
    if watch_dir is None:
        return None
    if watch_dir.is_file() and watch_dir.suffix == ".onnx":
        return watch_dir
    if not watch_dir.is_dir():
        return None
    for name in ("latest.onnx", "policy.onnx"):
        candidate = watch_dir / name
        if candidate.is_file():
            return candidate
    return None


def _watch_live(
    env: XgoDuckRaceNativeEnv,
    target: str,
    *,
    use_model_home: bool,
    action_scale: float,
    leg_alpha: float,
    head_alpha: float,
    lock_cmd: bool,
    cmd_x: float,
    cmd_z: float,
) -> None:
    import mujoco
    import mujoco.viewer

    env.reset(common_step_counter=10_000_000)
    pol: OnnxPolicyRunner | None = None
    active_path: Path | None = None
    active_mtime_ns = -1
    waited_msg = False

    mode_idx = 0
    mode_step = 0
    step_count = 0
    zero_action = np.zeros(14, dtype=np.float64)

    def _current_mode() -> tuple[str, np.ndarray]:
        if lock_cmd:
            return "locked", np.array([cmd_x, 0.0, cmd_z], dtype=np.float32)
        return WATCH_MODES[mode_idx]

    def _maybe_reload() -> None:
        nonlocal pol, active_path, active_mtime_ns, waited_msg, mode_idx, mode_step
        watch_dir = _resolve_watch_dir(target)
        candidate = _find_latest_onnx(watch_dir)
        if candidate is None:
            if not waited_msg:
                print(f"[watch] waiting for latest.onnx ({watch_dir or DEFAULT_LOG_ROOT})...", flush=True)
                waited_msg = True
            return
        try:
            mtime_ns = candidate.stat().st_mtime_ns
        except OSError:
            return
        if candidate == active_path and mtime_ns == active_mtime_ns:
            return
        try:
            new_pol = OnnxPolicyRunner(
                candidate,
                use_model_home=use_model_home,
                action_scale=action_scale,
                leg_alpha=leg_alpha,
                head_alpha=head_alpha,
            )
        except Exception as exc:
            print(f"[watch] reload deferred ({candidate.name}): {exc}", flush=True)
            return
        pol = new_pol
        active_path = candidate
        active_mtime_ns = mtime_ns
        waited_msg = False
        mode_idx = 0
        mode_step = 0
        env.reset(common_step_counter=10_000_000)
        pol.reset()
        print(f"[watch] loaded {candidate.parent.name}/{candidate.name}", flush=True)

    _maybe_reload()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.trunk_body_id
        viewer.cam.distance = 0.85
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 135.0
        while viewer.is_running():
            t0 = time.perf_counter()
            if step_count % 50 == 0:
                _maybe_reload()

            mode_name, twist = _current_mode()
            env.set_command(twist)
            if pol is None:
                _, _, _, term, _, info = env.step(zero_action)
                if term:
                    env.reset(common_step_counter=10_000_000)
            else:
                act = pol.act(env, twist)
                _, _, _, term, _, info = env.step(act)
                mode_step += 1
                if term:
                    env.reset(common_step_counter=10_000_000)
                    pol.reset()
                    mode_step = 0
                elif not lock_cmd and mode_step >= 300:  # 6 s per mode
                    mode_step = 0
                    mode_idx = (mode_idx + 1) % len(WATCH_MODES)
                    if mode_idx == 0:
                        env.reset(common_step_counter=10_000_000)
                        pol.reset()

            if step_count % 100 == 0 and pol is not None:
                label = f"{active_path.parent.name}/{active_path.name}" if active_path else "none"
                print(
                    f"[watch] mode={mode_name:<7} cmd=[{twist[0]:+.2f}, {twist[2]:+.2f}] "
                    f"spd={info['forward_speed']:+.3f} m/s hip_pk={info['peak_hip_torque']:.2f} Nm "
                    f"model={label}",
                    flush=True,
                )

            step_count += 1
            viewer.sync()
            dt = env.step_dt - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Speed Duck ONNX policies.")
    ap.add_argument("--onnx", action="append", default=[], help="ONNX policy path (repeatable).")
    ap.add_argument("--compare-stock", action="store_true", help="Include stock xgoduck_roller.onnx.")
    ap.add_argument(
        "--watch",
        nargs="?",
        const="AUTO",
        default=None,
        help="Live-watch a training run dir (or omit path to auto-detect LATEST_RUN.txt).",
    )
    ap.add_argument(
        "--lock-cmd",
        action="store_true",
        help="In --watch mode, hold --cmd-x/--cmd-z instead of cycling sprint/carve/brake.",
    )
    ap.add_argument("--no-model-home", action="store_true", help="Ignore ONNX default_joint_pos.")
    ap.add_argument("--action-scale", type=float, default=1.0)
    ap.add_argument("--leg-alpha", type=float, default=0.0)
    ap.add_argument("--head-alpha", type=float, default=0.0)
    ap.add_argument("--view", action="store_true", help="Launch passive viewer (use mjpython).")
    ap.add_argument("--cmd-x", type=float, default=1.0, help="Viewer twist cmd_x.")
    ap.add_argument("--cmd-z", type=float, default=0.0, help="Viewer twist heading error (rad).")
    args = ap.parse_args()

    env = XgoDuckRaceNativeEnv(play=True, seed=0)
    if args.watch is not None:
        _watch_live(
            env,
            args.watch,
            use_model_home=not args.no_model_home,
            action_scale=args.action_scale,
            leg_alpha=args.leg_alpha,
            head_alpha=args.head_alpha,
            lock_cmd=args.lock_cmd,
            cmd_x=args.cmd_x,
            cmd_z=args.cmd_z,
        )
        return

    paths: list[Path] = []
    if args.compare_stock:
        paths.append(STOCK_ROLLER_ONNX)
    paths.extend(Path(p) for p in args.onnx)
    if not paths:
        ap.error("Provide --watch, --compare-stock, or at least one --onnx <path>.")

    if args.view:
        pol = OnnxPolicyRunner(
            paths[-1],
            use_model_home=not args.no_model_home,
            action_scale=args.action_scale,
            leg_alpha=args.leg_alpha,
            head_alpha=args.head_alpha,
        )
        _view_policy(env, pol, np.array([args.cmd_x, 0.0, args.cmd_z], dtype=np.float32))
        return

    header = (
        f"{'Policy':<28} | {'Sprint(m/s)':>11} | {'Peak':>6} | {'Gait(qL*qR)':>11} | "
        f"{'HipTau RMS/Pk':>13} | {'Carve L/R deg':>13} | {'Brake 0->1s (m)':>17} | {'Falls':>5}"
    )
    print(header)
    print("-" * len(header))
    for p in paths:
        pol = OnnxPolicyRunner(
            p,
            use_model_home=not args.no_model_home,
            action_scale=args.action_scale,
            leg_alpha=args.leg_alpha,
            head_alpha=args.head_alpha,
        )
        sp = _run_sprint(env, pol)
        cl = _run_carve(env, pol, +0.6)
        cr = _run_carve(env, pol, -0.6)
        bk = _run_brake(env, pol)
        falls = sum([sp["sprint_fall"], cl["fall"], cr["fall"], bk["brake_fall"]])
        par = sp["sprint_parallel"]
        if sp["sprint_mean"] < 0.08:
            gait_tag = "stll"
        elif sp["sprint_par_err"] < 0.14 and par > -0.005:
            gait_tag = "slal"
        elif par < -0.005:
            gait_tag = "swiz"
        else:
            gait_tag = "mix "
        gait_str = f"{gait_tag} {par:+.3f}"
        label = p.parent.name + "/" + p.name if p.name == "policy.onnx" else p.name
        label = label[-28:]
        print(
            f"{label:<28} | {sp['sprint_mean']:>11.3f} | {sp['sprint_peak']:>6.3f} | "
            f"{gait_str:>11} | "
            f"{sp['sprint_rms_tau']:>5.2f}/{sp['sprint_peak_tau']:>5.2f}   | "
            f"{cl['yaw_deg']:>5.0f}/{cr['yaw_deg']:>5.0f} deg | "
            f"{bk['brake_entry']:>4.2f}->{bk['brake_1s']:>4.2f} ({bk['brake_dist']:>4.2f}) | "
            f"{falls:>2}/4"
        )


if __name__ == "__main__":
    main()
