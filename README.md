# OSP-FW: Noise-Propagated Fractional Whitening for Cross-Sensor Hyperspectral Anomaly Detection

PyTorch implementation of **OSP-FW** (*Operator-Space Physics Fractional Whitening*), a training-free, arbitrary-band (`B >= 8`) hyperspectral anomaly detector built on analytical residual-noise covariance propagation.

## Method Overview
- **Zero trainable weights**: Deterministic operator pipeline with fixed dimensionless physical scalars (no per-scene training, no channel truncation, no sensor metadata).
- **Exact degree-zero radiometric scale invariance**: Output maps are invariant to positive radiometric gain scaling and per-band additive offsets.
- **Four decoupled physical operators** (all implemented in `osp_fw.py`):
  1. **SMR** (`heteroscedastic_map_resolvent`): Orientation-agnostic band noise variance estimation and closed-form spectral Tikhonov resolvent exporting the propagated noise covariance $\boldsymbol{\Sigma}_{\mathrm{prop}}$.
  2. **BMB** (`bilateral_ring_background`): Multi-scale 8-direction edge-preserving bilateral Markov ring background ($\mathcal{R} = \{3, 7, 13\}$, center excluded).
  3. **BVC** (`bilateral_vector_coherent_3x3`): Restored-spectrum-guided $3\times 3$ vector-coherent aggregation and global context stream with analytical spatial variance tracking.
  4. **FPW** (`fractional_precision_mahalanobis`): Two-step Cauchy IRLS covariance estimation with parameter-free Oracle Approximating Shrinkage (OAS), anisotropic noise floor injection, and fractional power-whitening ($p = 0.85$) computed in `float64` for numerical stability.

## Repository Contents
- `osp_fw.py` — Core `OSPFWDetector`, `OSPFWConfig` (including leave-one-out ablation switches), and `detect_hsi_cube` NumPy wrapper.
- `demo.py` — Minimal self-check and CLI inference script for `.npy` / `.mat` cubes.
- `requirements.txt` — Python dependencies (`torch`, `numpy`, plus `scipy` for `.mat` loading).

## Installation
```bash
pip install -r requirements.txt
```

## Quickstart

### 1. Run built-in self-check
```bash
python demo.py
```

### 2. Run inference on a `.mat` or `.npy` hyperspectral cube
```bash
python demo.py --input scene.mat --data-key data --save score_map.npy
```

### 3. Python API
```python
import numpy as np
from osp_fw import OSPFWConfig, detect_hsi_cube

# cube: np.ndarray of shape (H, W, B) with B >= 8 spectral bands
score_map = detect_hsi_cube(cube, cfg=OSPFWConfig(), normalize_01=True)
```

### 4. Module Ablation Switches
```python
from osp_fw import OSPFWConfig, detect_hsi_cube

cfg_no_smr = OSPFWConfig(enable_smr=False)
cfg_no_bmb = OSPFWConfig(enable_bmb=False)
cfg_no_bvc = OSPFWConfig(enable_bvc=False)
cfg_no_fpw = OSPFWConfig(enable_fpw=False)
```

## Citation
BibTeX citation will be added upon acceptance/publication of the manuscript.
