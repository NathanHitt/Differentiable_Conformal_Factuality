import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
import copy
import numpy as np
import json
import matplotlib.pyplot as plt
import math
import random
from src.hard_conformal_factuality.non_conformity import r_score, annotate, highest_risk_graph
from src.hard_conformal_factuality.greedy import greedy_search
from src.hard_conformal_factuality.simult import simult_search, to_valid_array, risk_score
from src.differentiable_conformal_factuality import *
from src.reasonining_graph_dataset import *
import pandas as pd
import torchsort

def compute_quantile(scores, alpha):
    n = len(scores)
    scores = [-num for num in scores]
    scores.sort()

    index = math.ceil((n + 1) * (1 - alpha)) - 1

    # in case sample size is too small, must simply omit every claim
    if index > (n - 1):
        return -1000

    return -scores[index]

def soft_quantile(x, alpha, regularization_strength=1e-4):
    """Match hard quantile formula: ceil((n+1)*(1-alpha))"""
    if x.ndim == 1:
        x = x.unsqueeze(0)
    
    n = x.size(1)
    # Match your hard quantile formula
    target_index = np.ceil((n + 1) * (1 - alpha)) - 1  # 0-indexed
    
    # Soft sort
    x_sorted = torchsort.soft_sort(x, regularization_strength=regularization_strength)
    
    # Soft indexing with very sharp selection
    indices = torch.arange(n, dtype=torch.float32, device=x.device)
    sigma = 0.5
    weights = torch.exp(-((indices - target_index) / sigma) ** 2)
    weights = weights / weights.sum()
    
    return (weights * x_sorted[0]).sum()

def compute_nonconformity_score(x, y, noise_val, scorer, gamma = 1, lambda_ = 1, C=6, beta_mix=0.5, temp=0.001, beta=60.0):
    """
    Compute a single nonconformity score for one example.
    Returns the soft supremum tau directly.
    """
    # Get scores
    features = x['features']
    scores = scorer.forward(features)
    
    # Build tau grid
    adj = torch.tensor(x['adj']) if not isinstance(x['adj'], torch.Tensor) else x['adj']
    risk, tau_list = build_nonneg_tau(
        scores, adj, C=C, beta_mix=beta_mix, 
        scalar_noise=noise_val, margin=20
    )
    
    
    # Run pipeline
    tau_tilde, pi, cache = run_soft_supremum_pipeline(
        x=x, y=y, model = scorer,
        tau_list=tau_list,
        temp=temp, beta=beta,
        gamma=gamma, lambda_=lambda_,
        debug=False
    )
    
    return tau_tilde

def smooth_cal(X, Y, noise, scorer, alpha, beta_mix=0.5, beta=60.0, temp=0.001, gamma = 1, lambda_ = 1, regularization_strength=1e-2):
    """Fully differentiable calibration."""
    taus = []
    
    for x, y, n in zip(X, Y, noise):
        tau_est = compute_nonconformity_score(
            x, y, n, scorer, 
            beta_mix=beta_mix, beta=beta, temp=temp, gamma = gamma, lambda_ = lambda_
        )
        taus.append(tau_est)
    
    taus_tensor = torch.stack(taus)
    n_cal = len(taus)
    q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
    
    # Use SOFT quantile instead of hard
    tau_tilde = soft_quantile(taus_tensor, q, regularization_strength=regularization_strength)
    
    return tau_tilde

def smooth_predict(X, noise, scorer, tau_tilde, C=6, beta_mix=0.5, temp=0.1, gamma = 1, debug=False):
    """
    Smooth prediction: construct prediction sets using learned threshold.
    
    Args:
        X: list of test examples (graphs)
        noise: list of noise values for each example
        scorer: model that scores graph nodes
        tau_tilde: learned threshold from calibration (scalar tensor)
        C: maximum prediction set size
        beta_mix: mixing parameter for risk computation
        temp: temperature for soft operations
        debug: whether to print debug info
    
    Returns:
        predictions: list of prediction sets (or soft probabilities)
    """
    predictions = []
    
    # Convert tau_tilde to tensor if needed and ensure it's a 1D tensor
    if not isinstance(tau_tilde, torch.Tensor):
        tau_tilde = torch.tensor([tau_tilde], dtype=torch.float32)
    elif tau_tilde.ndim == 0:
        tau_tilde = tau_tilde.unsqueeze(0)
    
    for x, n in zip(X, noise):
        adj = torch.tensor(x['adj'])
        features = x['features']
        ancestors = torch.tensor(x['ancestors']) if not isinstance(x['ancestors'], torch.Tensor) else x['ancestors']
        
        # Get scores from model
        scores = scorer.forward(features)
        
        # Ensure risks are tensors
        if not isinstance(scores, torch.Tensor):
            scores = torch.tensor(scores, dtype=torch.float32)
        
        # Compute risks for all nodes
        risks = compute_risk(scores, adj=adj, scalar_noise=n, beta_mix=beta_mix, C=C)
        
        # 1. Soft Keep: nodes with risk <= tau_tilde
        # soft_keep expects [n] risks and [T] thresholds, returns [n, T]
        soft_keep_probs = soft_keep(risks, tau_tilde, temp=temp)  # should be [n, T]
        
        # Ensure it's exactly 2D [n, T] by squeezing extra dimensions
        while soft_keep_probs.ndim > 2:
            soft_keep_probs = soft_keep_probs.squeeze(1)  # Remove middle dimension
        
        # If it's 1D, make it 2D
        if soft_keep_probs.ndim == 1:
            soft_keep_probs = soft_keep_probs.unsqueeze(-1)
        
        # 2. Ancestor Coherence
        # Apply ancestor coherence (expects [n, T], returns log-space [n, T])
        log_coherent = ancestor_coherence(soft_keep_probs, ancestors, gamma=gamma)  # [n, T]
        coherent_probs = torch.exp(log_coherent).squeeze(-1)  # [n]
        
        if debug:
            print(f"Risks: {risks}")
            print(f"Soft keep probs: {soft_keep_probs.squeeze(-1)}")
            print(f"Coherent probs: {coherent_probs}")
        
        predictions.append({
            coherent_probs
        })
    
    return predictions


def compute_soft_retention_loss(
    soft_probs: List[torch.Tensor],
    labels: List[torch.Tensor],
    reduction: str = 'mean'
) -> torch.Tensor:
    """Maximize retention = minimize negative retention."""
    total_retention = 0.0
    
    for prob_set, y in zip(soft_probs, labels):
        probs = list(prob_set)[0] if isinstance(prob_set, set) else prob_set
        y = y.to(probs.device).float()
        
        # Sum retention (positive values)
        retention = (y * probs).sum()
        total_retention = total_retention + retention
    
    # Return NEGATIVE (so optimizer minimizes = maximizes retention)
    if reduction == 'mean':
        return -total_retention / len(soft_probs)
    elif reduction == 'sum':
        return -total_retention
    else:
        return -total_retention

