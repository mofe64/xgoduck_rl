"""Multiprocessing VecEnv wrapper around XgoDuckRaceNativeEnv for rsl_rl."""

from __future__ import annotations

import multiprocessing as mp
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .env import XgoDuckRaceNativeEnv


def _worker_loop(
    conn: mp.connection.Connection,
    envs_per_worker: int,
    base_seed: int,
    play: bool,
    curriculum_scale: float,
    max_episode_steps: int,
    gait: str,
    warm_start: bool,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    envs = [
        XgoDuckRaceNativeEnv(
            play=play,
            seed=base_seed + i,
            curriculum_scale=curriculum_scale,
            max_episode_steps=max_episode_steps,
            gait=gait,
            warm_start=warm_start,
        )
        for i in range(envs_per_worker)
    ]

    actor_buf = np.empty((envs_per_worker, 61), dtype=np.float32)
    critic_buf = np.empty((envs_per_worker, 78), dtype=np.float32)
    rew_buf = np.empty(envs_per_worker, dtype=np.float32)
    done_buf = np.empty(envs_per_worker, dtype=np.int64)
    timeout_buf = np.empty(envs_per_worker, dtype=bool)
    ep_len_buf = np.empty(envs_per_worker, dtype=np.int64)

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                step_counter = int(payload)
                for i, env in enumerate(envs):
                    oa, oc = env.reset(common_step_counter=step_counter)
                    actor_buf[i] = oa
                    critic_buf[i] = oc
                    ep_len_buf[i] = 0
                conn.send((actor_buf, critic_buf, ep_len_buf))
            elif cmd == "step":
                actions, step_counter = payload
                fwd_sum = 0.0
                fwd_max = -1e9
                whl_sum = 0.0
                tau_sum = 0.0
                r_wheel_sum = 0.0
                r_body_sum = 0.0
                r_brake_sum = 0.0
                r_slalom_sum = 0.0
                slalom_par_sum = 0.0
                slalom_par_err_sum = 0.0
                falls = 0
                vel_scale = 0.0
                for i, env in enumerate(envs):
                    oa, oc, rew, term, trunc, info = env.step(
                        actions[i], common_step_counter=step_counter
                    )
                    rew_buf[i] = rew
                    timeout_buf[i] = trunc
                    done = term or trunc
                    done_buf[i] = 1 if done else 0
                    fwd = info["forward_speed"]
                    fwd_sum += fwd
                    if fwd > fwd_max:
                        fwd_max = fwd
                    whl_sum += info["wheel_speed_mps"]
                    tau_sum += info["peak_hip_torque"]
                    r_wheel_sum += info.get("r_wheel", 0.0)
                    r_body_sum += info.get("r_body", 0.0)
                    r_brake_sum += info.get("r_brake", 0.0)
                    r_slalom_sum += info.get("r_slalom", 0.0)
                    slalom_par_sum += info.get("slalom_parallel", 0.0)
                    slalom_par_err_sum += info.get("slalom_par_err", 0.0)
                    vel_scale = info["vel_scale"]
                    if info.get("fall", False):
                        falls += 1
                    if done:
                        oa, oc = env.reset(common_step_counter=step_counter)
                    actor_buf[i] = oa
                    critic_buf[i] = oc
                    ep_len_buf[i] = env.episode_steps
                metrics = {
                    "fwd_sum": fwd_sum,
                    "fwd_max": fwd_max,
                    "whl_sum": whl_sum,
                    "tau_sum": tau_sum,
                    "r_wheel_sum": r_wheel_sum,
                    "r_body_sum": r_body_sum,
                    "r_brake_sum": r_brake_sum,
                    "r_slalom_sum": r_slalom_sum,
                    "slalom_par_sum": slalom_par_sum,
                    "slalom_par_err_sum": slalom_par_err_sum,
                    "falls": falls,
                    "vel_scale": vel_scale,
                }
                conn.send((actor_buf, critic_buf, rew_buf, done_buf, timeout_buf, ep_len_buf, metrics))
            elif cmd == "close":
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
    finally:
        conn.close()


class SubprocRaceVecEnv(VecEnv):
    """Spawn-based multiprocessing VecEnv satisfying rsl_rl + MjlabOnPolicyRunner."""

    def __init__(
        self,
        *,
        num_workers: int = 8,
        envs_per_worker: int = 16,
        seed: int = 42,
        play: bool = False,
        curriculum_scale: float = 1.0,
        max_episode_steps: int = 1000,
        gait: str = "slalom",
        warm_start: bool = False,
    ) -> None:
        self.num_workers = int(num_workers)
        self.envs_per_worker = int(envs_per_worker)
        self.num_envs = self.num_workers * self.envs_per_worker
        self.num_actions = 14
        self.max_episode_length = int(max_episode_steps)
        self.device = torch.device("cpu")
        self.cfg: dict[str, Any] = {
            "backend": "native_mujoco",
            "num_workers": self.num_workers,
            "envs_per_worker": self.envs_per_worker,
            "curriculum_scale": float(curriculum_scale),
            "play": bool(play),
            "gait": gait,
            "warm_start": bool(warm_start),
        }
        self._unwrapped = SimpleNamespace(common_step_counter=0)
        self._episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._actor_obs = torch.zeros(self.num_envs, 61, dtype=torch.float32, device=self.device)
        self._critic_obs = torch.zeros(self.num_envs, 78, dtype=torch.float32, device=self.device)
        self._closed = False

        ctx = mp.get_context("spawn")
        self._conns: list[mp.connection.Connection] = []
        self._procs: list[mp.Process] = []
        for wi in range(self.num_workers):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    self.envs_per_worker,
                    seed + wi * 1000,
                    play,
                    curriculum_scale,
                    max_episode_steps,
                    gait,
                    warm_start,
                ),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)

        self.reset()

    @property
    def unwrapped(self) -> Any:
        return self._unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self._episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self._episode_length_buf = value

    def get_observations(self) -> TensorDict:
        return TensorDict(
            {"actor": self._actor_obs.clone(), "critic": self._critic_obs.clone()},
            batch_size=[self.num_envs],
        )

    def reset(self) -> tuple[TensorDict, dict]:
        sc = int(self._unwrapped.common_step_counter)
        for conn in self._conns:
            conn.send(("reset", sc))
        epw = self.envs_per_worker
        for wi, conn in enumerate(self._conns):
            oa, oc, ep_lens = conn.recv()
            sl = slice(wi * epw, (wi + 1) * epw)
            self._actor_obs[sl] = torch.from_numpy(oa)
            self._critic_obs[sl] = torch.from_numpy(oc)
            self._episode_length_buf[sl] = torch.from_numpy(ep_lens)
        return self.get_observations(), {}

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        act_np = actions.detach().cpu().numpy().astype(np.float64, copy=False)
        self._unwrapped.common_step_counter += 1
        sc = int(self._unwrapped.common_step_counter)

        epw = self.envs_per_worker
        for wi, conn in enumerate(self._conns):
            sl = slice(wi * epw, (wi + 1) * epw)
            conn.send(("step", (act_np[sl], sc)))

        rew_t = torch.empty(self.num_envs, dtype=torch.float32, device=self.device)
        done_t = torch.empty(self.num_envs, dtype=torch.long, device=self.device)
        timeout_t = torch.empty(self.num_envs, dtype=torch.bool, device=self.device)

        fwd_sum = 0.0
        fwd_max = -1e9
        whl_sum = 0.0
        tau_sum = 0.0
        r_wheel_sum = 0.0
        r_body_sum = 0.0
        r_brake_sum = 0.0
        r_slalom_sum = 0.0
        slalom_par_sum = 0.0
        slalom_par_err_sum = 0.0
        falls = 0
        vel_scale = 0.0

        for wi, conn in enumerate(self._conns):
            oa, oc, rew, done, timeout, ep_lens, m = conn.recv()
            sl = slice(wi * epw, (wi + 1) * epw)
            self._actor_obs[sl] = torch.from_numpy(oa)
            self._critic_obs[sl] = torch.from_numpy(oc)
            rew_t[sl] = torch.from_numpy(rew)
            done_t[sl] = torch.from_numpy(done)
            timeout_t[sl] = torch.from_numpy(timeout)
            self._episode_length_buf[sl] = torch.from_numpy(ep_lens)

            fwd_sum += m["fwd_sum"]
            if m["fwd_max"] > fwd_max:
                fwd_max = m["fwd_max"]
            whl_sum += m["whl_sum"]
            tau_sum += m["tau_sum"]
            r_wheel_sum += m["r_wheel_sum"]
            r_body_sum += m["r_body_sum"]
            r_brake_sum += m["r_brake_sum"]
            r_slalom_sum += m["r_slalom_sum"]
            slalom_par_sum += m["slalom_par_sum"]
            slalom_par_err_sum += m["slalom_par_err_sum"]
            falls += m["falls"]
            vel_scale = m["vel_scale"]

        n = float(self.num_envs)
        extras = {
            "time_outs": timeout_t,
            "log": {
                "Race/mean_fwd_speed_mps": fwd_sum / n,
                "Race/max_fwd_speed_mps": fwd_max,
                "Race/mean_wheel_speed_mps": whl_sum / n,
                "Race/mean_peak_hip_torque_nm": tau_sum / n,
                "Race/vel_scale": vel_scale,
                "Race/fall_rate_per_step": falls / n,
                "Race/r_wheel": r_wheel_sum / n,
                "Race/r_body": r_body_sum / n,
                "Race/r_brake": r_brake_sum / n,
                "Race/r_slalom": r_slalom_sum / n,
                "Race/slalom_parallel": slalom_par_sum / n,
                "Race/slalom_par_err": slalom_par_err_sum / n,
            },
        }
        return self.get_observations(), rew_t, done_t, extras

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            try:
                conn.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
