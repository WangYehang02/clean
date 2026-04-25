"""Helpers for FMGAD."""

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr


def softmax_with_temperature(x: torch.Tensor, t: float = 1.0, dim: int = -1) -> torch.Tensor:
    return F.softmax(x / t, dim=dim)


def compute_smoothgnn_local_prior(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Per-node ||x_i - mean(neighbors(i))||_2 with incoming-edge aggregation."""
    with torch.no_grad():
        xf = x.float()
        src, dst = edge_index[0], edge_index[1]
        n = xf.size(0)
        neigh_sum = torch.zeros_like(xf)
        neigh_sum.index_add_(0, dst, xf[src])
        deg = torch.zeros(n, device=xf.device, dtype=xf.dtype)
        deg.index_add_(0, dst, torch.ones_like(xf[src, 0]))
        deg_u = deg.clamp_min(1.0).unsqueeze(-1)
        neigh_mean = neigh_sum / deg_u
        return torch.norm(xf - neigh_mean, p=2, dim=1)


def _robust_unit_interval(v: torch.Tensor) -> torch.Tensor:
    """Robustly scale tensor to [0,1] using percentile clipping."""
    q1 = torch.quantile(v, 0.05)
    q9 = torch.quantile(v, 0.95)
    if float(q9 - q1) <= 1e-12:
        vmin, vmax = v.min(), v.max()
        return (v - vmin) / (vmax - vmin + 1e-8)
    vc = torch.clamp(v, q1, q9)
    return (vc - q1) / (q9 - q1 + 1e-8)


def robust_unit_interval(v: torch.Tensor) -> torch.Tensor:
    """Public wrapper for robust [0,1] scaling."""
    return _robust_unit_interval(v)


def robust_zscore(v: torch.Tensor) -> torch.Tensor:
    """Robust z-score using median and MAD."""
    med = torch.median(v)
    mad = torch.median((v - med).abs())
    return (v - med) / (1.4826 * mad + 1e-8)


def compute_neighbor_knowledge_prior(
    x: torch.Tensor, edge_index: torch.Tensor, feature_weight: float = 0.8, degree_weight: float = 0.2
) -> torch.Tensor:
    """Neighbor-knowledge prior: feature inconsistency + degree inconsistency."""
    with torch.no_grad():
        xf = x.float()
        src, dst = edge_index[0], edge_index[1]
        n = xf.size(0)

        neigh_sum = torch.zeros_like(xf)
        neigh_sum.index_add_(0, dst, xf[src])

        deg = torch.zeros(n, device=xf.device, dtype=xf.dtype)
        deg.index_add_(0, dst, torch.ones_like(xf[src, 0]))
        deg_u = deg.clamp_min(1.0).unsqueeze(-1)
        neigh_mean = neigh_sum / deg_u

        feat_prior = torch.norm(xf - neigh_mean, p=2, dim=1)

        deg_col = deg.unsqueeze(-1)
        neigh_deg_sum = torch.zeros_like(deg_col)
        neigh_deg_sum.index_add_(0, dst, deg_col[src])
        neigh_deg_mean = neigh_deg_sum.squeeze(-1) / deg.clamp_min(1.0)
        deg_prior = (deg - neigh_deg_mean).abs() / (neigh_deg_mean.abs() + 1.0)

        feat_prior = _robust_unit_interval(feat_prior)
        deg_prior = _robust_unit_interval(deg_prior)
        return float(feature_weight) * feat_prior + float(degree_weight) * deg_prior


def calibrate_polarity_with_neighbor_knowledge(
    score: torch.Tensor,
    nk_prior: torch.Tensor,
    k_percent: float = 0.05,
    min_gain: float = 0.02,
    verbose: bool = False,
) -> Tuple[torch.Tensor, bool]:
    """Pick score orientation by maximizing alignment with neighbor-knowledge prior."""
    with torch.no_grad():
        s = score.reshape(-1).float()
        p = nk_prior.reshape(-1).float().to(s.device)
        n = int(s.numel())
        if n < 4 or p.numel() != n:
            return score, False

        k = max(int(n * float(k_percent)), 1)
        k = min(k, n // 2)
        if k < 1:
            return score, False

        p_np = p.detach().cpu().numpy().ravel()

        def _orientation_obj(v: torch.Tensor) -> float:
            v_np = v.detach().cpu().numpy().ravel()
            rho, _ = spearmanr(v_np, p_np)
            rho_f = 0.0 if rho is None or (isinstance(rho, float) and np.isnan(rho)) else float(rho)
            _, top_idx = torch.topk(v, k, largest=True)
            _, bot_idx = torch.topk(v, k, largest=False)
            tail_gap = float(torch.median(p[top_idx]) - torch.median(p[bot_idx]))
            return rho_f + tail_gap

        smin, smax = s.min(), s.max()
        sn = (s - smin) / (smax - smin + 1e-8)
        flipped = 1.0 - sn

        obj_keep = _orientation_obj(sn)
        obj_flip = _orientation_obj(flipped)
        gain = obj_flip - obj_keep

        if verbose:
            print(
                f"[NK-Probe] obj_keep={obj_keep:.4f}, obj_flip={obj_flip:.4f}, gain={gain:.4f}, min_gain={min_gain}",
                flush=True,
            )

        if gain > float(min_gain):
            return flipped, True
        return score, False


def calibrate_polarity_robust(
    score: torch.Tensor,
    local_prior: torch.Tensor,
    k_percent: float = 0.05,
    margin: float = 1.05,
    spearman_threshold: float = -0.1,
    verbose: bool = False,
) -> Tuple[torch.Tensor, bool]:
    """Unsupervised polarity: Spearman(score, prior); if rho < threshold flip. Else tail median on prior."""
    with torch.no_grad():
        s = score.reshape(-1).float()
        prior = local_prior.reshape(-1).float().to(s.device)
        n = int(s.numel())
        if n < 2 or prior.numel() != n:
            return score, False
        smin, smax = s.min(), s.max()
        span = float(smax - smin)
        if span <= 1e-12:
            return score, False

        s_np = s.detach().cpu().numpy().ravel()
        prior_np = prior.detach().cpu().numpy().ravel()
        if np.std(s_np) <= 1e-12 or np.std(prior_np) <= 1e-12:
            if verbose:
                print("[Robust-Probe] skip Spearman: near-constant score or prior", flush=True)
            rho_f = None
        else:
            rho, _ = spearmanr(s_np, prior_np)
            if rho is None or (isinstance(rho, float) and np.isnan(rho)):
                rho_f = None
            else:
                rho_f = float(rho)

        if rho_f is not None and rho_f < float(spearman_threshold):
            if verbose:
                print(f"[Robust-Probe] rho(score,prior)={rho_f:.3f} < {spearman_threshold}. Flipping.", flush=True)
            return 1.0 - (s - smin) / (smax - smin + 1e-8), True

        k = max(int(n * float(k_percent)), 1)
        k = min(k, n // 2)
        if k < 1:
            return score, False

        _, top_idx = torch.topk(s, k, largest=True)
        _, bot_idx = torch.topk(s, k, largest=False)
        prior_top_med = torch.median(prior[top_idx])
        prior_bot_med = torch.median(prior[bot_idx])

        if verbose:
            print(
                f"[Robust-Probe] tail medians: top-k prior={float(prior_top_med):.4f}, "
                f"bot-k prior={float(prior_bot_med):.4f} (margin={margin})",
                flush=True,
            )

        if float(prior_bot_med) > float(prior_top_med) * float(margin):
            if verbose:
                print("[Robust-Probe] bot tail median prior > top × margin. Flipping.", flush=True)
            return 1.0 - (s - smin) / (smax - smin + 1e-8), True

        return score, False
