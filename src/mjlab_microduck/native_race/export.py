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
