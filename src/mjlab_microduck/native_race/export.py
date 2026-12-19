"""ONNX exporter producing runtime-ready `xgoduck_runtime_arduino` policies."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from mjlab.rl.exporter_utils import attach_metadata_to_onnx

from .env import DEFAULT_ROLLER_JOINT_POS, SERVO_JOINT_NAMES

_OBS_NAMES = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
    "head_command",
    "body_command",
)


def export_policy_onnx(
    runner,
    onnx_path: str | Path,
    run_path: str | None = None,
) -> Path:
    """Export an rsl_rl runner policy to ONNX with baked obs normalization & metadata."""
    out = Path(onnx_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    runner.export_policy_to_onnx(str(out.parent), out.name)

    metadata = {
        "run_path": run_path or str(out.parent),
        "joint_names": list(SERVO_JOINT_NAMES),
        "joint_stiffness": [1.0] * len(SERVO_JOINT_NAMES),
        "joint_damping": [0.0] * len(SERVO_JOINT_NAMES),
        "default_joint_pos": [float(v) for v in DEFAULT_ROLLER_JOINT_POS],
        "command_names": ["twist", "head_pose"],
        "observation_names": list(_OBS_NAMES),
        "action_scale": 1.0,
    }
    attach_metadata_to_onnx(os.fspath(out), metadata)

    # Verify with onnxruntime immediately.
    sess = ort.InferenceSession(os.fspath(out), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    output = sess.get_outputs()[0]
    if list(inp.shape) != [1, 61]:
        raise ValueError(f"Expected ONNX input [1, 61], got {inp.shape}")
    if list(output.shape) != [1, 14]:
        raise ValueError(f"Expected ONNX output [1, 14], got {output.shape}")
    dummy = np.zeros((1, 61), dtype=np.float32)
    y = sess.run([output.name], {inp.name: dummy})[0]
    if y.shape != (1, 14) or not np.isfinite(y).all():
        raise ValueError(f"ONNX sanity inference failed: shape={y.shape}, finite={np.isfinite(y).all()}")

    return out


def load_actor_from_onnx(runner, onnx_path: str | Path) -> dict:
    """Warm-start an rsl_rl actor + EmpiricalNormalization directly from an ONNX graph.

    Applies exact home-pose alignment when the ONNX `default_joint_pos` metadata
    differs from `DEFAULT_ROLLER_JOINT_POS`, so `actor(obs_env) == actor_onnx(obs_onnx) + delta_home`.
    """
    import onnx
    import torch
    from onnx import numpy_helper
    from tensordict import TensorDict

    path = Path(onnx_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Warm-start ONNX not found: {path}")

    model = onnx.load(str(path))
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in model.graph.initializer}

    # Locate the Div node that divides by (std + eps) right after obs_normalizer Sub.
    sub_outputs = {o for n in model.graph.node if n.op_type == "Sub" for o in n.output}
    div_name = None
    for n in model.graph.node:
        if n.op_type == "Div" and n.input[0] in sub_outputs and n.input[1] in inits:
            div_name = n.input[1]
            break
    if div_name is None:
        raise RuntimeError(f"Could not locate obs_normalizer Div initializer in {path}")

    mean = inits["obs_normalizer._mean"].reshape(1, 61)
    div_arr = inits[div_name].reshape(1, 61)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    if "default_joint_pos" in meta:
        onnx_home = np.array(
            [float(v) for v in meta["default_joint_pos"].split(",")], dtype=np.float32
        )
        if onnx_home.shape != (14,) or not np.isfinite(onnx_home).all():
            raise ValueError(f"Invalid default_joint_pos metadata in {path}")
    else:
        onnx_home = DEFAULT_ROLLER_JOINT_POS.astype(np.float32)

    env_home = DEFAULT_ROLLER_JOINT_POS.astype(np.float32)
    delta_home = onnx_home - env_home

    # Exact affine shift for q_rel (obs[6:20]), prev_action (obs[34:48]), and output bias.
    mean_shifted = mean.copy()
    mean_shifted[0, 6:20] += delta_home
    mean_shifted[0, 34:48] += delta_home

    actor = runner.alg.actor
    norm = actor.obs_normalizer
    eps = float(norm.eps)
    std = np.maximum(0.0, div_arr - eps)
    var = std * std

    with torch.no_grad():
        norm._mean.copy_(torch.from_numpy(mean_shifted).to(norm._mean.device, norm._mean.dtype))
        norm._std.copy_(torch.from_numpy(std).to(norm._std.device, norm._std.dtype))
        norm._var.copy_(torch.from_numpy(var).to(norm._var.device, norm._var.dtype))
        norm.count.fill_(10_000_000)

        for layer_idx in (0, 2, 4, 6):
            w_key = f"mlp.{layer_idx}.weight"
            b_key = f"mlp.{layer_idx}.bias"
            w = inits[w_key]
            b = inits[b_key].copy()
            if layer_idx == 6:
                b = b + delta_home
            layer = actor.mlp[layer_idx]
            layer.weight.copy_(torch.from_numpy(w).to(layer.weight.device, layer.weight.dtype))
            layer.bias.copy_(torch.from_numpy(b).to(layer.bias.device, layer.bias.dtype))

    # Bit-for-bit parity check between ONNX Runtime and loaded PyTorch actor.
    rng = np.random.default_rng(12345)
    obs_env = rng.normal(0.0, 0.2, size=(1, 61)).astype(np.float32)
    # Unused/zero-variance slots (cmd_y, head_command, body_command) are always 0.
    obs_env[0, 49] = 0.0
    obs_env[0, 51:61] = 0.0
    obs_onnx = obs_env.copy()
    obs_onnx[0, 6:20] -= delta_home
    obs_onnx[0, 34:48] -= delta_home

    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    y_onnx = sess.run([out_name], {inp_name: obs_onnx})[0].reshape(14)
    q_target_onnx = onnx_home + y_onnx

    was_training = actor.training
    norm_was_training = norm.training
    actor.eval()
    norm.eval()
    with torch.no_grad():
        td = TensorDict(
            {"actor": torch.from_numpy(obs_env).to(next(actor.parameters()).device)},
            batch_size=[1],
        )
        y_pt = actor(td).cpu().numpy().reshape(14)
    if was_training:
        actor.train()
    if norm_was_training:
        norm.train()
    q_target_pt = env_home + y_pt

    max_err = float(np.max(np.abs(q_target_pt - q_target_onnx)))
    if not np.isfinite(max_err) or max_err >= 1e-4:
        raise RuntimeError(
            f"ONNX warm-start parity check failed: max|q_target_pt - q_target_onnx| = {max_err}"
        )

    return {
        "onnx_path": str(path),
        "max_delta_home_deg": float(np.max(np.abs(np.rad2deg(delta_home)))),
        "parity_max_err": max_err,
    }
