"""Train XgoDuck Speed Duck locally on Apple Silicon using native C MuJoCo + PPO.

Example:
    uv run python scripts/native_race/train_mac.py \
        --num-workers 8 --envs-per-worker 16 --max-iterations 4000
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.utils.os import dump_yaml

from mjlab_microduck.native_race import (
    SubprocRaceVecEnv,
    export_policy_onnx,
    load_actor_from_onnx,
)


class LiveExportRunner(MjlabOnPolicyRunner):
    """Runner that atomically refreshes `latest.onnx` on every checkpoint save."""

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        out_dir = Path(path).parent
        tmp_path = out_dir / "latest.tmp.onnx"
        latest_path = out_dir / "latest.onnx"
        try:
            export_policy_onnx(self, tmp_path, run_path=str(path))
            os.replace(tmp_path, latest_path)
            print(f"[train_mac] refreshed {latest_path.name} (iter {self.current_learning_iteration})", flush=True)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            print(f"[train_mac] WARNING: live latest.onnx export failed: {exc}", flush=True)


def build_train_cfg(
    *,
    max_iterations: int,
    save_interval: int,
    seed: int,
    run_name: str,
    num_steps_per_env: int = 24,
    init_std: float = 0.35,
) -> dict:
    """Exact hyperparameter match to `XgoduckRaceRlCfg` (rsl-rl-lib 5.0.1)."""
    return {
        "class_name": "OnPolicyRunner",
        "experiment_name": "xgoduck_race_native",
        "run_name": run_name,
        "logger": "tensorboard",
        "upload_model": False,
        "wandb_project": "mjlab_microduck",
        "wandb_tags": (),
        "seed": int(seed),
        "num_steps_per_env": int(num_steps_per_env),
        "max_iterations": int(max_iterations),
        "save_interval": int(save_interval),
        "clip_actions": None,
        "resume": False,
        "load_run": ".*",
        "load_checkpoint": "model_.*.pt",
        "obs_groups": {"actor": ("actor",), "critic": ("critic",)},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": (512, 256, 128),
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": float(init_std),
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": (512, 256, 128),
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "optimizer": "adam",
            "normalize_advantage_per_mini_batch": False,
            "share_cnn_encoders": False,
            "symmetry_cfg": None,
        },
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Speed Duck locally with native C MuJoCo.")
    ap.add_argument("--num-workers", type=int, default=8, help="Spawned worker processes.")
    ap.add_argument("--envs-per-worker", type=int, default=16, help="MuJoCo envs per worker.")
    ap.add_argument("--num-steps-per-env", type=int, default=24, help="Rollout horizon per env.")
    ap.add_argument("--max-iterations", type=int, default=4000, help="PPO iterations to run.")
    ap.add_argument("--save-interval", type=int, default=100, help="Checkpoint & latest.onnx interval.")
    ap.add_argument(
        "--curriculum-scale",
        type=float,
        default=1.0,
        help="Divides curriculum step thresholds (e.g. 0.5 ramps 2x faster).",
    )
    ap.add_argument(
        "--gait",
        choices=("free", "slalom", "swizzle"),
        default="free",
        help="Skating gait reward style (default: free Speed Duck).",
    )
    ap.add_argument(
        "--warm-start-onnx",
        type=str,
        default=None,
        help="Optional ONNX policy to warm-start actor weights + normalizer from.",
    )
    ap.add_argument(
        "--critic-warmup-iters",
        type=int,
        default=40,
        help="Initial iterations to freeze actor while critic fits returns (warm-start only).",
    )
    ap.add_argument(
        "--fine-tune-lr",
        type=float,
        default=3.0e-4,
        help="Learning rate reset right when unfreezing a warm-started actor.",
    )
    ap.add_argument(
        "--init-std",
        type=float,
        default=None,
        help="Override initial Gaussian action std (default: 0.25 warm-start, 0.35 fresh).",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", type=str, default="xgoduck_race_mac")
    ap.add_argument("--resume", type=str, default=None, help="Optional checkpoint .pt path.")
    ap.add_argument("--torch-threads", type=int, default=4, help="Main-process PyTorch threads.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume and args.warm_start_onnx:
        raise SystemExit("error: cannot pass both --resume and --warm-start-onnx.")
    init_std = (
        float(args.init_std)
        if args.init_std is not None
        else (0.25 if args.warm_start_onnx else 0.35)
    )
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs") / "rsl_rl" / "xgoduck_race_native" / f"{stamp}_{args.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir.parent / "LATEST_RUN.txt").write_text(str(log_dir.resolve()) + "\n", encoding="utf-8")

    train_cfg = build_train_cfg(
        max_iterations=args.max_iterations,
        save_interval=args.save_interval,
        seed=args.seed,
        run_name=args.run_name,
        num_steps_per_env=args.num_steps_per_env,
        init_std=init_std,
    )
    dump_yaml(log_dir / "params" / "agent.yaml", train_cfg)

    num_envs = args.num_workers * args.envs_per_worker
    steps_per_iter = num_envs * args.num_steps_per_env
    print(
        f"[train_mac] native MuJoCo Speed Duck | gait={args.gait} | "
        f"warm_start={bool(args.warm_start_onnx)} (init_std={init_std}) | "
        f"workers={args.num_workers} envs/worker={args.envs_per_worker} (total={num_envs}) | "
        f"steps/iter={steps_per_iter} | iters={args.max_iterations} | "
        f"curriculum_scale={args.curriculum_scale}"
    )
    print(f"[train_mac] log_dir={log_dir.resolve()}")

    env = SubprocRaceVecEnv(
        num_workers=args.num_workers,
        envs_per_worker=args.envs_per_worker,
        seed=args.seed,
        curriculum_scale=args.curriculum_scale,
        gait=args.gait,
        warm_start=bool(args.warm_start_onnx),
    )
    runner = LiveExportRunner(env, train_cfg, str(log_dir), device="cpu")
    start_iter = 0
    if args.resume:
        print(f"[train_mac] resuming from {args.resume}")
        runner.load(args.resume, map_location="cpu")
        start_iter = int(runner.current_learning_iteration)
    elif args.warm_start_onnx:
        info = load_actor_from_onnx(runner, args.warm_start_onnx)
        print(
            f"[train_mac] warm-started actor from {info['onnx_path']} "
            f"(max_delta_home={info['max_delta_home_deg']:.2f} deg, "
            f"parity_max_err={info['parity_max_err']:.2e})"
        )

    t0 = time.perf_counter()
    interrupted = False
    try:
        warmup = (
            min(max(0, args.critic_warmup_iters), args.max_iterations)
            if args.warm_start_onnx
            else 0
        )
        if warmup > 0:
            print(f"[train_mac] critic warmup: freezing actor for {warmup} iters (fixed LR)...")
            orig_schedule = runner.alg.schedule
            runner.alg.schedule = "fixed"
            for p in runner.alg.actor.parameters():
                p.requires_grad = False
            runner.alg.actor.obs_normalizer.eval()
            runner.learn(num_learning_iterations=warmup, init_at_random_ep_len=True)
            for p in runner.alg.actor.parameters():
                p.requires_grad = True
            runner.alg.actor.obs_normalizer.train()
            runner.alg.learning_rate = float(args.fine_tune_lr)
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = float(args.fine_tune_lr)
            runner.alg.schedule = orig_schedule
            runner.alg.desired_kl = 0.008
            remaining = args.max_iterations - warmup
            if remaining > 0:
                print(
                    f"[train_mac] unfreezing actor at lr={args.fine_tune_lr:.1e}, "
                    f"desired_kl=0.008 for remaining {remaining} iters..."
                )
                runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
        else:
            runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[train_mac] interrupted — saving checkpoint & exporting ONNX...")
    finally:
        elapsed = max(1e-6, time.perf_counter() - t0)
        done_iters = max(0, int(runner.current_learning_iteration) - start_iter)
        total_steps = done_iters * steps_per_iter
        print(
            f"[train_mac] finished iters={done_iters} steps={total_steps:,} "
            f"in {elapsed:.1f}s ({total_steps / elapsed:,.0f} steps/s overall)"
        )
        final_ckpt = log_dir / f"model_{runner.current_learning_iteration}.pt"
        runner.save(str(final_ckpt))
        onnx_path = log_dir / "policy.onnx"
        export_policy_onnx(runner, onnx_path, run_path=str(final_ckpt))
        print(f"[train_mac] saved {final_ckpt}")
        print(f"[train_mac] exported {onnx_path}")
        env.close()

    if interrupted:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
