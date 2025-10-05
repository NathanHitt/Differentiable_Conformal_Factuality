import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn import datasets
#import torchsort
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset
import json
import networkx as nx
from typing import Dict, List, Any, Tuple


def soft_keep(scores: torch.Tensor, tau_list: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    """
    risk:   [n]
    tau_list: [T]
    returns:  [n, T] soft keep probs for each node vs each tau
    """
    risk = scores
    margin = tau_list[None, :] - risk[:, None]
    result = torch.sigmoid(margin / temp)
    return result

def ancestor_coherence(
    scores: torch.Tensor, 
    ancestors: torch.Tensor, 
    gamma: float = 1.0,  # NEW: decay factor
    eps: float = 1e-9
) -> torch.Tensor:
    """
    Enforce ancestor coherence with optional decay.
    Args:
        scores: [n, T] per-node keep probs at each τ
        ancestors: [n, n] bool/int ancestor matrix
        gamma: decay factor for ancestor influence
               γ=1.0: full geometric mean (current behavior)
               γ=0.0: ignore ancestors (only use self)
               γ>1.0: amplify ancestor influence
    Returns:
        log_coherent: [n, T]
    """
    n, T = scores.shape
    log_scores = torch.log(scores + eps)
    
    ancestor_with_self = ancestors | torch.eye(n, dtype=torch.bool, device=ancestors.device)
    coherent = torch.zeros_like(scores)
    
    for v in range(n):
        anc = torch.where(ancestor_with_self[:, v])[0]
        # Weighted average: self gets weight 1, ancestors get weight gamma
        is_self = (anc == v).float()
        weights = is_self + gamma * (1 - is_self)
        weights = weights / weights.sum()
        
        coherent[v] = (weights.unsqueeze(1) * log_scores[anc]).sum(dim=0)
    
    return coherent

def size_invariant_validity_negatives(
    log_coherent: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Validity on negatives (log-space).
    Returns log Q_τ over the τ grid: shape [T], each ≤ 0.
    """
    neg_mask = (labels == 0).float().unsqueeze(1)  # [n, 1]
    N_neg = neg_mask.sum().clamp(min=1.0)
    probs = log_coherent.exp().clamp(max=1.0 - eps)
    log_terms = torch.log1p(-probs) * neg_mask     # log(1 - p)
    logQ = log_terms.sum(dim=0) / N_neg            # [T], ≤ 0
    return logQ

# -------------------------------
# NEW: violation from logQ = 1 - normalize(logQ)
# -------------------------------

def violation_from_logQ(
    log_validity: torch.Tensor,  # [T], each ≤ 0
    eps: float = 1e-12
) -> torch.Tensor:
    """
    Transform log-validity into an increasing 'violation' curve without accumulation:
        1) Normalize logQ to [0,1]
        2) Take complement: V = 1 - normalize(logQ)
    Returns:
        V: [T] in [0,1], increasing with τ in expectation.
    """
    z = log_validity
    z_min = torch.min(z)
    z_max = torch.max(z)
    # normalize to [0,1] (handles degenerate ranges robustly)
    z_hat = (z - z_min) / (z_max - z_min + eps)
    V = 1.0 - z_hat
    
    return V


def soft_supremum_from_violation(
    tau_list: torch.Tensor,
    V: torch.Tensor,
    beta: float = 8.0,
    lambda_: float = 1.0,  # NEW: violation penalty weight
    eps: float = 1e-12,
    debug: bool = False
):
    """
    Soft supremum with trade-off between high τ and low violation.
    Args:
        lambda_: weight for violation penalty
                 λ=1.0: balanced (current behavior)
                 λ>1.0: prefer lower violation (more conservative)
                 λ<1.0: prefer higher τ (more aggressive)
    """
    norm = lambda z: (z - z.min()) / (z.max() - z.min() + eps)
    tau_hat = norm(tau_list)
    V_hat = norm(V)  # Also normalize V for fair weighting
    
    s = tau_hat - lambda_ * V_hat
    pi = torch.softmax(beta * s, dim=0)
    tau_tilde = (pi * tau_list).sum()
    
    if debug:
        print(f"\n=== DEBUG soft_supremum (λ={lambda_:.2f}) ===")
        print(f"tau_hat: {tau_hat}")
        print(f"V_hat: {V_hat}")
        print(f"s = τ_hat - {lambda_:.2f}*V_hat: {s}")
        print(f"pi: {pi}")
        print(f"tau_tilde: {tau_tilde}")
    
    return tau_tilde, pi



def compute_risk(scores, adj, scalar_noise, C, beta_mix):
    risk = C - scores
    if beta_mix > 0:
        n = risk.numel()
        r2 = risk.clone()
        for i in range(n):
            desc = torch.where(adj[i, :] == 1)[0]
            if desc.numel() > 0:
                med = risk[desc].median()
                r2[i] = (1 - beta_mix) * risk[i] + beta_mix * med
        risk = r2

    if scalar_noise is not None:
        risk = risk + float(scalar_noise)

    return risk


def build_nonneg_tau(
    scores: torch.Tensor,
    adj: torch.Tensor,
    *,
    C: float = 6.0,
    beta_mix: float = 0.0,
    scalar_noise: float | None = None,
    margin: float = 20.0,
    debug: bool = False
):
    device = scores.device

    if debug:
        print("\n=== DEBUG build_nonneg_tau ===")
        print("Raw input scores:", scores.tolist())
        print("Adjacency matrix shape:", adj.shape)

    risk = compute_risk(scores=scores, adj = adj, scalar_noise=scalar_noise, C = C, beta_mix= beta_mix)

    # Detach before unique to prevent gradient flow
    tau_unique = torch.unique(risk.detach(), sorted=True)
    tau_min = risk.min() - margin
    tau_max = risk.max() + margin
    tau_list = torch.cat([tau_min.view(1), tau_unique, tau_max.view(1)], dim=0)

    if debug:
        print("Tau grid (with sentinels):", tau_list.tolist())
        print("=== END DEBUG build_nonneg_tau ===\n")

    return risk, tau_list

# -------------------------------
# UPDATED: main pipeline (no cumulative hazard)
# -------------------------------

def run_soft_supremum_pipeline(
    x,                           # dict: x['ancestors'] [n,n]; (x['features'] if using model)
    y: torch.Tensor,             # [n] labels in {0,1}
    tau_list: torch.Tensor | None = None,
    *,
    model=None,
    C: float = 6.0,
    beta_mix: float = 0.0,
    scalar_noise: float | None = None,
    temp: float = 0.2,
    beta: float = 8.0,           # softmax sharpness
    gamma=1.0,      # NEW: ancestor decay
    lambda_=1.0,    # NEW: violation penalty
    eps_keep: float = 1e-8,
    eps_val: float = 1e-6,
    debug: bool = False,
    debug_probs: bool = False,
):
    """Differentiable approximation using V := 1 - normalize(log Q_τ)."""
    ancestors = x['ancestors']
    device = ancestors.device if torch.is_tensor(ancestors) else torch.device('cpu')
    ancestors = torch.as_tensor(ancestors, device=device)
    y = y.to(device)

    # Get scores from model
    scores = model.forward(x['features'])
    scores = scores.to(device).float()

    # Build risk & τ-grid
    risk, tau_built = build_nonneg_tau(
        scores, torch.tensor(x['adj']), 
        C=C, beta_mix=beta_mix, scalar_noise=scalar_noise
    )
    if tau_list is None:
        tau_list = tau_built

    tau_list = tau_list.to(device).sort().values

    # (1) soft keep
    p_keep = soft_keep(risk, tau_list, temp=temp)

    # (2) ancestor coherence with gamma
    log_coherent = ancestor_coherence(p_keep, ancestors, gamma=gamma, eps=eps_keep)

    # (3) validity on negatives
    log_validity = size_invariant_validity_negatives(log_coherent, y, eps=eps_val)

    # (4) violation
    V = violation_from_logQ(log_validity)

    # (5) soft supremum with lambda_
    tau_tilde, pi = soft_supremum_from_violation(tau_list, V, beta=beta, lambda_=lambda_)

    tau_risk = tau_tilde.item()          # risk units
    t_score  = C - tau_risk              # boundary in score units

    if debug:
        print("=== DEBUG: soft-supremum pipeline (1 - normalized logQ) ===")
        for idx, val in enumerate(risk):
            print(f"  Claim {idx}: final_risk={val.item():.4f}")
        print(f"\nTau list [T]:\n{tau_list}")
        print(f"Soft keep p_keep [n,T]:\n{p_keep}")
        print(f"Log coherent [n,T]:\n{log_coherent}")
        print(f"log_validity = log Q_τ [T] (≤0):\n{log_validity}")
        print(f"Violation V = 1 - normalize(log Q_τ) [T]:\n{V}")
        print(f"Soft weights pi [T]:\n{pi}")
        print("Soft supremum (risk τ):", tau_risk)
        print("Soft boundary (score t):", t_score)

    if debug_probs:
        p_coherent = log_coherent.exp().clamp(max=1.0 - 1e-12)  # [n,T]
        Q = log_validity.exp().clamp(max=1.0 - 1e-12)           # [T]
        print("=== DEBUG (prob-space) ===")
        print(f"Coherent probs p_coherent [n,T]:\n{p_coherent}")
        print(f"Per-τ validity Q_τ [T]:\n{Q}")

    cache = {
        "risk": risk, "tau_list": tau_list,
        "p_keep": p_keep, "log_coherent": log_coherent,
        "log_validity": log_validity, "V": V, "pi": pi
    }
    return tau_tilde, pi, cache