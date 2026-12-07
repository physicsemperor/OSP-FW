"""Minimal quickstart script for OSP-FW Hyperspectral Anomaly Detection.

Examples:
    # 1) Built-in synthetic self-check (arbitrary bands & radiometric scale invariance)
    python demo.py

    # 2) Run OSP-FW on a .npy or .mat hyperspectral cube (H x W x B)
    python demo.py --input scene.mat --data-key data --save score_map.npy
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from osp_fw import OSPFWConfig, OSPFWDetector, detect_hsi_cube


def _make_synthetic_cube(H: int = 64, W: int = 64, B: int = 128, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy = np.linspace(-1.0, 1.0, H)[:, None, None]
    xx = np.linspace(-1.0, 1.0, W)[None, :, None]
    bb = np.linspace(0.0, math.pi, B)[None, None, :]
    cube = (
        1.5
        + 0.6 * np.sin(bb) * (0.5 + 0.5 * np.cos(2.0 * xx + yy))
        + 0.4 * np.cos(2.0 * bb) * (0.5 + 0.5 * np.sin(2.5 * yy - xx))
        + 0.3 * np.sin(3.0 * bb + 0.5) * np.exp(-(xx ** 2 + yy ** 2))
        + 0.02 * rng.standard_normal((H, W, B))
    )
    sig = (np.cos(1.7 * bb) + 0.6 * np.sin(2.9 * bb))[0, 0, :]
    cube[16:18, 18:20, :] += 0.35 * sig
    cube[42:44, 46:48, :] += 0.35 * sig
    return cube.astype(np.float32)


def _load_cube(path: Path, data_key: str) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)
    if path.suffix.lower() == ".mat":
        from scipy.io import loadmat

        mat = loadmat(path)
        if data_key not in mat:
            keys = [k for k in mat.keys() if not k.startswith("__")]
            raise KeyError(f"Key '{data_key}' not found in {path}. Available keys: {keys}")
        return mat[data_key]
    raise ValueError(f"Unsupported file format: {path.suffix} (expected .npy or .mat)")


def run_self_check(device: Optional[str] = None) -> None:
    print("[1/2] Checking arbitrary band support (B in {46, 102, 200, 276})...")
    for B in (46, 102, 200, 276):
        cube = _make_synthetic_cube(H=32, W=32, B=B, seed=B)
        score = detect_hsi_cube(cube, device=device, normalize_01=True)
        assert score.shape == (32, 32) and np.isfinite(score).all()
    print("      PASS")

    print("[2/2] Checking exact radiometric scale & offset invariance (alpha in [1e-2, 1e4])...")
    det = OSPFWDetector().double()
    cube = _make_synthetic_cube(H=64, W=64, B=128, seed=7)
    x0 = torch.from_numpy(cube.astype(np.float64)).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        s0 = det(x0)
        offset = torch.linspace(-5.0, 10.0, 128, dtype=torch.float64).view(1, 128, 1, 1)
        max_err = max(float((det(a * x0 + offset) - s0).abs().max().item()) for a in (1e-2, 1e1, 1e4))
    assert max_err < 1e-10, f"Scale invariance error too high: {max_err:.3e}"
    print(f"      PASS (max_abs_err = {max_err:.3e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="OSP-FW Hyperspectral Anomaly Detection")
    parser.add_argument("--input", type=Path, default=None, help="Path to HSI cube (.npy or .mat, shape H x W x B)")
    parser.add_argument("--data-key", type=str, default="data", help="MAT variable name for HSI cube")
    parser.add_argument("--device", type=str, default=None, help="Torch device ('cuda' or 'cpu')")
    parser.add_argument("--save", type=Path, default=None, help="Optional output path (.npy) for normalized score map")
    args = parser.parse_args()

    if args.input is None:
        run_self_check(device=args.device)
        return

    cube = _load_cube(args.input, args.data_key)
    score_map = detect_hsi_cube(cube, cfg=OSPFWConfig(), device=args.device, normalize_01=True)
    print(f"Processed {args.input.name}: shape={cube.shape}, score range=[{score_map.min():.4f}, {score_map.max():.4f}]")
    if args.save is not None:
        np.save(args.save, score_map)
        print(f"Saved anomaly score map to {args.save}")


if __name__ == "__main__":
    main()
