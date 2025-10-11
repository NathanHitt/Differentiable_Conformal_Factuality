import torch
import torch.nn as nn


class ForwardScorer(nn.Module):
    """
    Simple forward scorer that extracts a specific feature column.

    This is useful for testing or when you want to use a pre-computed score
    (like self-frequency) directly without learning.
    """
    def __init__(self, feature_index: int = 0):
        """
        Args:
            feature_index: which feature column to use as the score
        """
        super().__init__()
        self.feature_index = feature_index

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Extract a single feature column as scores.

        Args:
            features: [n, m] feature matrix

        Returns:
            scores: [n] scores (the specified feature column)
        """
        # Handle case where features might have extra dimensions
        if features.ndim == 3:
            features = features.squeeze(-1)

        # Extract the specified feature column
        scores = features[:, self.feature_index]

        # Ensure it's 1D
        if scores.ndim != 1:
            scores = scores.squeeze()

        return scores


class LogisticClaimScorer(nn.Module):
    """Simple logistic regression claim scorer."""
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 3:
            features = features.squeeze(-1)
        return self.linear(features).squeeze(-1)


class MLPClaimScorer(nn.Module):
    """2-layer MLP with normalization and dropout."""
    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 3:
            features = features.squeeze(-1)
        return self.layers(features).squeeze(-1)