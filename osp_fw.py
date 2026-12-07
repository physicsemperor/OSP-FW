"""Operator-Space Physics Fractional Whitening (OSP-FW) for Cross-Sensor HAD.

Training-free, arbitrary-band (B >= 8) hyperspectral anomaly detector built on
analytical residual-noise covariance propagation:
  1. SMR (Heteroscedastic Spectral Resolvent): Orientation-agnostic per-band noise
     estimation + closed-form spectral Tikhonov resolvent R_lam and propagated
     residual noise covariance Sigma_prop = R_lam diag(sigma2_b) R_lam^T.
  2. BMB (Bilateral Markov Background): Multi-scale 8-direction edge-preserving
     bilateral ring background (center excluded) + per-pixel variance factor eta_bg.
  3. BVC (Bilateral Vector-Coherent Aggregation): Restored-spectrum-guided 3x3
     coherent residual aggregation + joint spatial variance factor eta_joint.
  4. FPW (Fractional Power-Whitening): Two-step Cauchy IRLS covariance estimation
     with parameter-free Oracle Approximating Shrinkage (OAS), anisotropic noise
     floor injection (gamma * eta * Sigma_prop), and fractional whitening (p = 0.85).

Observation model:
    X = B + A + S_str + N  in R^{N x B x H x W}
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Gaussian consistency factor for Charbonnier-Huber weight w = (1 + (z / (2.5 * E[|z|]))^2)^{-1/2}:
# sqrt(E[w * z^2] / E[w]) = 0.926545 for z ~ N(0, 1).
CHARB_GAUSS_CAL: float = 0.926545


@dataclass(frozen=True)
class OSPFWConfig:
    """Fixed dimensionless physical parameters and decoupled LOO ablation switches.

    Mapping to manuscript notation:
      - lam_map        -> lambda       (spectral bridging strength, SMR)
      - ring_radii     -> R            (multi-scale bilateral ring radii, BMB)
      - bilateral_temp -> T_bg         (photometric temperature, BMB)
      - tau_coh        -> T_coh        (spectral coherence temperature, BVC)
      - coh_sigma      -> sigma_s      (3x3 spatial Gaussian bandwidth, BVC & global stream)
      - w_pix          -> omega_pix    (single-pixel local stream fusion weight)
      - w_glob         -> omega_glob   (global context stream fusion weight)
      - gamma_noise    -> gamma        (propagated noise covariance floor weight, FPW)
      - frac_power     -> p            (fractional power-whitening exponent, FPW)
      - irls_iters     -> IRLS passes  (two-step Cauchy IRLS, FPW)
    """

    lam_map: float = 120.0
    ring_radii: Tuple[int, ...] = (3, 7, 13)
    bilateral_temp: float = 0.50
    tau_coh: float = 0.80
    coh_sigma: float = 0.85
    w_pix: float = 0.25
    w_glob: float = 0.20
    gamma_noise: float = 2.5
    frac_power: float = 0.85
    irls_iters: int = 2

    # Decoupled leave-one-out ablation switches (all True in full OSP-FW)
    enable_smr: bool = True
    enable_bmb: bool = True
    enable_bvc: bool = True
    enable_fpw: bool = True


# ---------------------------------------------------------------------------
# 1. Degree-Zero Homogeneous Radiance Scale Normalization & Robust Scale
# ---------------------------------------------------------------------------

def homogeneous_scale_norm(x: torch.Tensor, eps_rel: float = 1e-3) -> torch.Tensor:
    """Subtract per-band spatial mean and normalize by degree-one homogeneous Charbonnier scale.

    Satisfies homogeneous_scale_norm(alpha * x + c_b) == homogeneous_scale_norm(x)
    for all alpha > 0 and per-band additive offsets c_b.
    """
    u = x - x.mean(dim=(-2, -1), keepdim=True)
    rms = torch.sqrt((u * u).mean(dim=(-3, -2, -1), keepdim=True) + 1e-30)
    scale = torch.sqrt(u * u + (eps_rel * rms) ** 2).mean(dim=(-3, -2, -1), keepdim=True)
    return u / scale


def homogeneous_charbonnier_std(
    u: torch.Tensor,
    dim: Tuple[int, ...],
    keepdim: bool = True,
    eps_rel: float = 1e-2,
) -> torch.Tensor:
    """Smooth, outlier-resistant, degree-one homogeneous standard deviation estimator."""
    rms = torch.sqrt((u * u).mean(dim=dim, keepdim=True) + 1e-30)
    s1 = torch.sqrt(u * u + (eps_rel * rms) ** 2).mean(dim=dim, keepdim=True)
    r = u / (2.5 * s1)
    w = torch.rsqrt(1.0 + r * r)
    var_rob = (w * u * u).sum(dim=dim, keepdim=True) / w.sum(dim=dim, keepdim=True)
    std_rob = torch.sqrt(var_rob + (1e-4 * s1) ** 2) / CHARB_GAUSS_CAL
    if not keepdim:
        for d in sorted(dim, reverse=True):
            std_rob = std_rob.squeeze(d)
    return std_rob


# ---------------------------------------------------------------------------
# 2. Module 1 (SMR): Orientation-Agnostic Noise Estimation & Spectral Resolvent
# ---------------------------------------------------------------------------

def spectral_curvature(x: torch.Tensor) -> torch.Tensor:
    """Second-order spectral curvature (D_2 x)_b = x_b - 0.5 * (x_{b-1} + x_{b+1}) with reflective boundaries."""
    if x.shape[1] < 3:
        return torch.zeros_like(x)
    x_pad = torch.cat([x[:, 1:2, :, :], x, x[:, -2:-1, :, :]], dim=1)
    return x - 0.5 * (x_pad[:, :-2, :, :] + x_pad[:, 2:, :, :])


def build_spectral_dtd(num_bands: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Construct symmetric PSD spectral curvature Gram matrix D_2^T D_2 of shape (B, B)."""
    D = torch.eye(num_bands, dtype=dtype, device=device)
    idx = torch.arange(1, num_bands - 1, device=device)
    D[idx, idx - 1] = -0.5
    D[idx, idx + 1] = -0.5
    D[0, 1] = -1.0
    D[num_bands - 1, num_bands - 2] = -1.0
    return D.T @ D


def estimate_band_noise_variance(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unsupervised, stripe- and anomaly-resistant per-band noise & signal variance estimator.

    Blends vertical (dy) and horizontal (dx) first-order spatial differences via smooth
    negative-power mean (orientation-agnostic under pushbroom stripes) with row-norm-normalized
    second-order spectral curvature (row norm sqrt(2) at endpoints, sqrt(1.5) in interior).

    Returns:
        (sigma2_b, sig_var_b), each of shape (N, B, 1, 1).
    """
    B = x.shape[1]
    dy = (x[:, :, 1:, :] - x[:, :, :-1, :]) / math.sqrt(2.0)
    dx = (x[:, :, :, 1:] - x[:, :, :, :-1]) / math.sqrt(2.0)
    std_y = homogeneous_charbonnier_std(dy, dim=(-2, -1), keepdim=True)
    std_x = homogeneous_charbonnier_std(dx, dim=(-2, -1), keepdim=True)
    std_sp = torch.pow(0.5 * (torch.pow(std_y, -4.0) + torch.pow(std_x, -4.0)), -0.25)

    if B >= 3:
        norm_vec = torch.full((1, B, 1, 1), math.sqrt(1.5), dtype=x.dtype, device=x.device)
        norm_vec[0, 0, 0, 0] = math.sqrt(2.0)
        norm_vec[0, B - 1, 0, 0] = math.sqrt(2.0)
        d_lam = spectral_curvature(x) / norm_vec
        std_lam = homogeneous_charbonnier_std(d_lam, dim=(-2, -1), keepdim=True)
        sigma_b = torch.pow(0.5 * (torch.pow(std_sp, -4.0) + torch.pow(std_lam, -4.0)), -0.25)
    else:
        sigma_b = std_sp

    sigma2_b = sigma_b * sigma_b
    xc = x - x.mean(dim=(-2, -1), keepdim=True)
    tot_std_b = homogeneous_charbonnier_std(xc, dim=(-2, -1), keepdim=True)
    tot_var_b = tot_std_b * tot_std_b
    diff = tot_var_b - sigma2_b
    sig_var_b = 0.5 * (diff + torch.sqrt(diff * diff + (0.05 * tot_var_b) ** 2))
    return sigma2_b, sig_var_b


def heteroscedastic_map_resolvent(
    x: torch.Tensor,
    sigma2_b: torch.Tensor,
    sig_var_b: torch.Tensor,
    lam_map: float,
    eps_rel: float = 1e-3,
    return_prop_cov: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form heteroscedastic spectral resolvent with SNR-based channel precision:

        pi_b       = sig_var_b / (sigma2_b + eps_rel * v_bar)
        x_hat      = (diag(pi) + lam_map * D_2^T D_2)^{-1} diag(pi) x
        Sigma_prop = R_lam diag(sigma2_b) R_lam^T
    """
    N, B, H, W = x.shape
    if B < 3 or lam_map <= 0.0:
        if return_prop_cov:
            return x, torch.diag_embed(sigma2_b.reshape(N, B))
        return x

    DtD = build_spectral_dtd(B, x.dtype, x.device).unsqueeze(0)
    v_bar = sig_var_b.mean(dim=1, keepdim=True) + 1e-30
    sig2_flat = sigma2_b.reshape(N, B)
    sv_flat = sig_var_b.reshape(N, B)
    v_bar_flat = v_bar.reshape(N, 1)
    pi_dimless = sv_flat / (sig2_flat + eps_rel * v_bar_flat)
    A = torch.diag_embed(pi_dimless) + lam_map * DtD

    rhs = (x * pi_dimless.view(N, B, 1, 1)).reshape(N, B, H * W)
    s_out = torch.linalg.solve(A, rhs).reshape(N, B, H, W)
    if not return_prop_cov:
        return s_out

    eye_b = torch.eye(B, dtype=x.dtype, device=x.device).unsqueeze(0).expand(N, B, B)
    A_inv = torch.linalg.solve(A, eye_b)
    w_mid = (pi_dimless * pi_dimless * sig2_flat).unsqueeze(1)
    prop_cov = torch.bmm(A_inv * w_mid, A_inv.transpose(1, 2))
    prop_cov = 0.5 * (prop_cov + prop_cov.transpose(1, 2))
    return s_out, prop_cov


# ---------------------------------------------------------------------------
# 3. Module 2 (BMB): Multi-Scale Edge-Preserving Bilateral Markov Ring Background
# ---------------------------------------------------------------------------

def bilateral_ring_background(
    x: torch.Tensor,
    radii: Tuple[int, ...] = (3, 7, 13),
    temp: float = 0.50,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant 8-direction multi-scale bilateral ring background + per-pixel eta_bg_map.

    Because the center pixel is excluded from its ring neighborhood, the first-order
    frozen-weight local residual noise variance factor is (1 + eta_bg_map(i)), where
    eta_bg_map(i) = sum_j w_{ij}^2 / (sum_j w_{ij})^2.
    """
    N, B, H, W = x.shape
    s2 = (x * x).mean(dim=(-3, -2, -1), keepdim=True) + 1e-30
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    acc_num = torch.zeros_like(x)
    acc_den = torch.zeros((N, 1, H, W), dtype=x.dtype, device=x.device)
    acc_w2 = torch.zeros((N, 1, H, W), dtype=x.dtype, device=x.device)

    for rad in radii:
        pmode = "reflect" if (H > rad and W > rad) else "replicate"
        x_pad = F.pad(x, (rad, rad, rad, rad), mode=pmode)
        for dy, dx in dirs:
            y0 = rad + dy * rad
            x0 = rad + dx * rad
            nbr = x_pad[:, :, y0 : y0 + H, x0 : x0 + W]
            dist2 = ((x - nbr) ** 2).mean(dim=1, keepdim=True) / s2
            w = torch.exp(-dist2 / temp)
            acc_num = acc_num + w * nbr
            acc_den = acc_den + w
            acc_w2 = acc_w2 + w * w

    bg = acc_num / (acc_den + 1e-30)
    eta_bg_map = acc_w2 / (acc_den * acc_den + 1e-30)
    return bg, eta_bg_map


# ---------------------------------------------------------------------------
# 4. Module 3 (BVC): Spectral-Guided Edge-Preserving Vector-Coherent Aggregation
# ---------------------------------------------------------------------------

def bilateral_vector_coherent_3x3(
    r: torch.Tensor,
    guide: torch.Tensor,
    tau_coh: float = 0.80,
    spatial_sigma: float = 0.85,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Edge-preserving 3x3 bilateral vector aggregation + per-pixel variance factor eta_coh_map."""
    N, B, H, W = r.shape
    s2 = (guide * guide).mean(dim=(-3, -2, -1), keepdim=True) + 1e-30
    pmode = "reflect" if (H > 1 and W > 1) else "replicate"
    r_pad = F.pad(r, (1, 1, 1, 1), mode=pmode)
    g_pad = F.pad(guide, (1, 1, 1, 1), mode=pmode)

    acc_num = torch.zeros_like(r)
    acc_den = torch.zeros((N, 1, H, W), dtype=r.dtype, device=r.device)
    acc_w2 = torch.zeros((N, 1, H, W), dtype=r.dtype, device=r.device)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w_sp = math.exp(-0.5 * (dy * dy + dx * dx) / (spatial_sigma * spatial_sigma))
            y0, x0 = 1 + dy, 1 + dx
            g_nbr = g_pad[:, :, y0 : y0 + H, x0 : x0 + W]
            r_nbr = r_pad[:, :, y0 : y0 + H, x0 : x0 + W]
            if dy == 0 and dx == 0:
                w = torch.full((N, 1, H, W), w_sp, dtype=r.dtype, device=r.device)
            else:
                dist2 = ((guide - g_nbr) ** 2).mean(dim=1, keepdim=True) / s2
                w = w_sp * torch.exp(-dist2 / tau_coh)
            acc_num = acc_num + w * r_nbr
            acc_den = acc_den + w
            acc_w2 = acc_w2 + w * w

    r_agg = acc_num / (acc_den + 1e-30)
    eta_coh_map = acc_w2 / (acc_den * acc_den + 1e-30)
    return r_agg, eta_coh_map


def vector_coherent_spatial_blur(
    x: torch.Tensor,
    kernel_size: int = 3,
    sigma: float = 0.85,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Band-shared separable 2D Gaussian filter + exact analytical variance factor eta_g = sum(k^2)."""
    N, B, H, W = x.shape
    pad = kernel_size // 2
    grid = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - pad
    k1 = torch.exp(-0.5 * (grid / sigma) ** 2)
    k1 = k1 / k1.sum()
    k2_2d = k1[:, None] * k1[None, :]
    eta_g = (k2_2d * k2_2d).sum().view(1, 1, 1).expand(N, 1, 1)
    k2 = k2_2d.view(1, 1, kernel_size, kernel_size).expand(B, 1, kernel_size, kernel_size)
    pmode = "reflect" if (H > pad and W > pad) else "replicate"
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode=pmode), k2, groups=B), eta_g


# ---------------------------------------------------------------------------
# 5. Module 4 (FPW): Noise-Propagated IRLS-OAS Fractional Power-Whitening
# ---------------------------------------------------------------------------

def fractional_precision_mahalanobis(
    r: torch.Tensor,
    noise_cov: torch.Tensor,
    power: float = 0.85,
    gamma_noise: float = 2.5,
    irls_iters: int = 2,
) -> torch.Tensor:
    """Scale-invariant Noise-Propagated IRLS-OAS Fractional Power-Whitening scorer:

        Sigma_OAS = (1 - rho_OAS) * Sigma_IRLS + rho_OAS * tr_mean * I
        Sigma_reg = Sigma_OAS + gamma_noise * noise_cov + 1e-6 * tr_mean * I
        d_p^2(z)  = tr_mean^{p - 1} * (z - mu)^T Sigma_reg^{-p} (z - mu)

    Executed in float64 eigendecomposition for strict numerical conditioning.
    """
    orig_dtype = r.dtype
    N, B, H, W = r.shape
    M = H * W
    X = r.to(torch.float64).reshape(N, B, M).transpose(1, 2)
    nc64 = noise_cov.to(torch.float64)
    eye_b = torch.eye(B, dtype=torch.float64, device=r.device).unsqueeze(0)
    w = torch.ones((N, M), dtype=torch.float64, device=r.device)

    for it in range(max(1, irls_iters)):
        w_norm = w / (w.sum(dim=1, keepdim=True) + 1e-30)
        mu = torch.bmm(w_norm.unsqueeze(1), X)
        Xc = X - mu
        cov = torch.bmm(Xc.transpose(1, 2), Xc * w_norm.unsqueeze(2))
        cov = 0.5 * (cov + cov.transpose(1, 2))
        tr_s = cov.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True).unsqueeze(2)
        tr_mean = tr_s / float(B)

        # Parameter-free Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010)
        tr_s2 = (cov * cov).sum(dim=(1, 2), keepdim=True)
        n_eff = 1.0 / ((w_norm * w_norm).sum(dim=1, keepdim=True).unsqueeze(2) + 1e-30)
        num = (1.0 - 2.0 / float(B)) * tr_s2 + tr_s * tr_s
        den = (n_eff + 1.0 - 2.0 / float(B)) * (tr_s2 - (tr_s * tr_s) / float(B)) + 1e-30
        rho_raw = num / den
        rho = rho_raw / torch.sqrt(1.0 + rho_raw * rho_raw)
        cov_oas = (1.0 - rho) * cov + rho * tr_mean * eye_b

        cov_reg = cov_oas + gamma_noise * nc64 + 1e-6 * tr_mean * eye_b + 1e-30 * eye_b
        evals, evecs = torch.linalg.eigh(cov_reg)
        tr_flat = tr_mean.squeeze(2) + 1e-30
        inv_pow = torch.pow(torch.sqrt(evals * evals + 1e-60) / tr_flat, -power) / tr_flat
        proj = torch.bmm(Xc, evecs)
        d2 = ((proj * proj) * inv_pow.unsqueeze(1)).sum(dim=2)
        if it < irls_iters - 1:
            d2_scale = d2.mean(dim=1, keepdim=True) + 1e-30
            w = 1.0 / (1.0 + (d2 / (2.0 * d2_scale)) ** 2)

    return d2.reshape(N, H, W).to(orig_dtype)


# ---------------------------------------------------------------------------
# 6. End-to-End OSP-FW Detector & NumPy Convenience Wrapper
# ---------------------------------------------------------------------------

class OSPFWDetector(nn.Module):
    """Operator-Space Physics Fractional Whitening (OSP-FW) Hyperspectral Anomaly Detector."""

    def __init__(self, cfg: Optional[OSPFWConfig] = None):
        super().__init__()
        self.cfg = cfg or OSPFWConfig()

    @staticmethod
    def _mean_norm(s: torch.Tensor) -> torch.Tensor:
        return s / (s.mean(dim=(-2, -1), keepdim=True) + 1e-30)

    def decompose(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run scale normalization and SMR front-end on raw HSI tensor of shape (N, B, H, W)."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (N, B, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] < 8:
            raise ValueError(f"OSP-FW requires contiguous hyperspectral cubes with B >= 8, got B={x.shape[1]}")
        cfg = self.cfg
        x_cur = homogeneous_scale_norm(x)
        sigma2_b, sig_var_b = estimate_band_noise_variance(x_cur)
        if cfg.enable_smr:
            x_map, prop_cov = heteroscedastic_map_resolvent(
                x_cur, sigma2_b, sig_var_b, lam_map=cfg.lam_map, eps_rel=1e-3, return_prop_cov=True
            )
        else:
            x_map = x_cur
            prop_cov = torch.diag_embed(sigma2_b.reshape(x_cur.shape[0], x_cur.shape[1]))

        return {
            "x_norm": x_cur,
            "x_restored": x_map,
            "sigma2_b": sigma2_b,
            "sig_var_b": sig_var_b,
            "prop_cov": prop_cov,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute non-negative scale-invariant anomaly score map (N, H, W) from (N, B, H, W)."""
        cfg = self.cfg
        out = self.decompose(x)
        xm = out["x_restored"]
        pc = out["prop_cov"]

        if cfg.enable_fpw:
            gamma_n = cfg.gamma_noise
            p_eff = cfg.frac_power
            irls_n = cfg.irls_iters
        else:
            gamma_n = 0.0
            p_eff = 1.0
            irls_n = 1

        def score(r_in: torch.Tensor, pc_in: torch.Tensor) -> torch.Tensor:
            return self._mean_norm(
                fractional_precision_mahalanobis(
                    r_in, pc_in, power=p_eff, gamma_noise=gamma_n, irls_iters=irls_n
                )
            )

        # Global spectral context stream
        if cfg.enable_bvc:
            xm_g, eta_g = vector_coherent_spatial_blur(xm, kernel_size=3, sigma=cfg.coh_sigma)
            pc_g = pc * eta_g
        else:
            xm_g = xm
            pc_g = pc
        s_glob = score(xm_g, pc_g)

        # Local residual stream via BMB
        if cfg.enable_bmb:
            b_bil, eta_bg_map = bilateral_ring_background(xm, radii=cfg.ring_radii, temp=cfg.bilateral_temp)
            r_loc = xm - b_bil
        else:
            r_loc = xm
            eta_bg_map = torch.zeros((xm.shape[0], 1, xm.shape[2], xm.shape[3]), dtype=xm.dtype, device=xm.device)

        eta_res_mean = (1.0 + eta_bg_map).mean(dim=(-2, -1)).view(xm.shape[0], 1, 1)
        s_pix = score(r_loc, pc * eta_res_mean)

        # Coherent local stream via BVC
        if cfg.enable_bvc:
            r_coh, eta_coh_map = bilateral_vector_coherent_3x3(
                r_loc, xm, tau_coh=cfg.tau_coh, spatial_sigma=cfg.coh_sigma
            )
            eta_joint = (eta_coh_map * (1.0 + eta_bg_map)).mean(dim=(-2, -1)).view(xm.shape[0], 1, 1)
            s_coh = score(r_coh, pc * eta_joint)
            s_loc = cfg.w_pix * s_pix + (1.0 - cfg.w_pix) * s_coh
        else:
            s_loc = s_pix

        return (1.0 - cfg.w_glob) * s_loc + cfg.w_glob * s_glob


@torch.no_grad()
def detect_hsi_cube(
    cube_hwc: np.ndarray,
    cfg: Optional[OSPFWConfig] = None,
    device: Optional[str] = None,
    normalize_01: bool = False,
) -> np.ndarray:
    """Run OSP-FW on a single NumPy hyperspectral cube of shape (H, W, B).

    Args:
        cube_hwc: 3D array (H, W, B) with B >= 8 spectral bands (raw radiance or reflectance).
        cfg: Optional OSPFWConfig instance (uses paper defaults when None).
        device: Torch device string ('cuda', 'cpu', or None for auto-selection).
        normalize_01: If True, min-max normalize output map to [0, 1].

    Returns:
        2D float32 anomaly score map of shape (H, W).
    """
    arr = np.asarray(cube_hwc, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D HSI cube (H, W, B), got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input HSI cube contains NaN or Inf values")
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    detector = OSPFWDetector(cfg).to(dev).eval()
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(dev)
    score_map = detector(tensor)[0].detach().cpu().numpy().astype(np.float32)
    if normalize_01:
        s_min, s_max = float(score_map.min()), float(score_map.max())
        if s_max > s_min:
            score_map = ((score_map - s_min) / (s_max - s_min)).astype(np.float32)
        else:
            score_map = np.zeros_like(score_map, dtype=np.float32)
    return score_map
