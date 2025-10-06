import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
from src.cal_pred_loss import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Tuple
import numpy as np
import random
import math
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

def set_seed(seed: int):
    """Set all random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_indices(indices: List[int], cal_ratio: float = 0.5) -> Tuple[List[int], List[int]]:
    """Split indices into two groups."""
    split_point = int(len(indices) * cal_ratio)
    return indices[:split_point], indices[split_point:]

def split_dataset(dataset, train_ratio: float = 0.7, val_ratio: float = 0.15, seed: int = 42):
    """Split dataset into train/val/test indices."""
    n = len(dataset)
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return indices[:train_end], indices[train_end:val_end], indices[val_end:]


def get_data_batch(dataset, indices: List[int], noise_dict: Dict[int, float]):
    """Extract data batch for given indices."""
    return (
        [dataset.x[i] for i in indices],
        [dataset.y[i] for i in indices],
        [noise_dict[i] for i in indices]
    )
