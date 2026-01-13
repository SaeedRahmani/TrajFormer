"""
Loss functions for multi-modal trajectory prediction.

Implements Negative Log-Likelihood (NLL) loss for probabilistic predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def nll_loss(predictions, targets, confidences, reduce=True):
    """
    Negative Log-Likelihood loss for multi-modal predictions.
    
    Computes the negative log-likelihood of the ground truth under the
    predicted distribution over multiple modes.
    
    Args:
        predictions: Predicted trajectories (batch_size, num_agents, n_modes, future_length, output_dim)
        targets: Ground truth trajectories (batch_size, num_agents, future_length, output_dim)
        confidences: Mode confidences (batch_size, num_agents, n_modes)
        reduce: Whether to reduce to scalar loss
        
    Returns:
        loss: NLL loss value
    """
    batch_size, num_agents, n_modes, future_length, output_dim = predictions.shape
    
    # Expand targets for broadcasting
    targets_expanded = targets.unsqueeze(2)  # (batch, agents, 1, future, dim)
    
    # Compute distance for each mode
    # Shape: (batch, agents, n_modes, future, dim)
    errors = predictions - targets_expanded
    
    # L2 distance per timestep
    distances = torch.sqrt(torch.sum(errors ** 2, dim=-1) + 1e-6)  # (batch, agents, n_modes, future)
    
    # Average over time
    mode_errors = distances.mean(dim=-1)  # (batch, agents, n_modes)
    
    # Compute log-likelihood for each mode
    # Using Gaussian assumption: p(y|mode) = exp(-0.5 * error^2 / sigma^2) / (sigma * sqrt(2*pi))
    # For simplicity, we use MSE-based likelihood
    sigma = 1.0  # Standard deviation (can be learned)
    log_likelihoods = -0.5 * (mode_errors / sigma) ** 2  # (batch, agents, n_modes)
    
    # Add log of mode probabilities
    log_probs = torch.log(confidences + 1e-8)  # (batch, agents, n_modes)
    
    # Log-sum-exp for numerical stability
    log_likelihood_total = torch.logsumexp(log_likelihoods + log_probs, dim=-1)  # (batch, agents)
    
    # Negative log-likelihood
    nll = -log_likelihood_total
    
    if reduce:
        return nll.mean()
    else:
        return nll


def winner_takes_all_loss(predictions, targets, confidences, reduce=True):
    """
    Winner-Takes-All loss for multi-modal predictions.
    
    Only penalizes the best-matching mode.
    
    Args:
        predictions: Predicted trajectories (batch_size, num_agents, n_modes, future_length, output_dim)
        targets: Ground truth trajectories (batch_size, num_agents, future_length, output_dim)
        confidences: Mode confidences (batch_size, num_agents, n_modes)
        reduce: Whether to reduce to scalar loss
        
    Returns:
        loss: WTA loss value
    """
    batch_size, num_agents, n_modes, future_length, output_dim = predictions.shape
    
    # Expand targets
    targets_expanded = targets.unsqueeze(2)  # (batch, agents, 1, future, dim)
    
    # Compute MSE for each mode
    errors = predictions - targets_expanded
    mse_per_mode = (errors ** 2).mean(dim=(3, 4))  # (batch, agents, n_modes)
    
    # Find best mode (minimum error)
    best_mode_idx = mse_per_mode.argmin(dim=-1)  # (batch, agents)
    
    # Select best mode errors
    best_mode_mse = mse_per_mode.gather(2, best_mode_idx.unsqueeze(-1)).squeeze(-1)
    
    # Also add confidence loss (cross-entropy)
    # Encourage high confidence for best mode
    best_mode_one_hot = F.one_hot(best_mode_idx, n_modes).float()
    confidence_loss = F.cross_entropy(
        confidences.reshape(-1, n_modes),
        best_mode_one_hot.reshape(-1, n_modes),
        reduction='none'
    ).reshape(batch_size, num_agents)
    
    # Combined loss
    loss = best_mode_mse + 0.1 * confidence_loss
    
    if reduce:
        return loss.mean()
    else:
        return loss


class MultiModalLoss(nn.Module):
    """
    Multi-modal loss module combining trajectory and confidence losses.
    
    Args:
        loss_type: Type of loss ('nll', 'wta', 'mse')
        regression_weight: Weight for regression loss
        confidence_weight: Weight for confidence loss
    """
    
    def __init__(self, loss_type='nll', regression_weight=1.0, confidence_weight=0.1):
        super().__init__()
        self.loss_type = loss_type
        self.regression_weight = regression_weight
        self.confidence_weight = confidence_weight
    
    def forward(self, predictions, targets, confidences, mask=None):
        """
        Compute multi-modal loss.
        
        Args:
            predictions: Predicted trajectories (batch_size, num_agents, n_modes, future_length, output_dim)
            targets: Ground truth trajectories (batch_size, num_agents, future_length, output_dim)
            confidences: Mode confidences (batch_size, num_agents, n_modes)
            mask: Valid mask (batch_size, num_agents, future_length)
            
        Returns:
            loss: Total loss
            loss_dict: Dictionary of individual loss components
        """
        # Apply mask if provided
        if mask is not None:
            mask_expanded = mask.unsqueeze(2).unsqueeze(-1)  # (batch, agents, 1, future, 1)
            predictions = predictions * mask_expanded
            targets = targets * mask.unsqueeze(-1)
        
        # Compute trajectory loss
        if self.loss_type == 'nll':
            traj_loss = nll_loss(predictions, targets, confidences)
        elif self.loss_type == 'wta':
            traj_loss = winner_takes_all_loss(predictions, targets, confidences)
        else:  # mse
            # Simple MSE loss on best mode
            targets_expanded = targets.unsqueeze(2)
            errors = predictions - targets_expanded
            mse_per_mode = (errors ** 2).mean(dim=(3, 4))
            traj_loss = mse_per_mode.min(dim=-1)[0].mean()
        
        # Confidence regularization (encourage diverse confidences)
        confidence_entropy = -(confidences * torch.log(confidences + 1e-8)).sum(dim=-1).mean()
        confidence_reg = -confidence_entropy  # Negative because we want to maximize entropy
        
        # Total loss
        total_loss = (self.regression_weight * traj_loss + 
                     self.confidence_weight * confidence_reg)
        
        loss_dict = {
            'total_loss': total_loss.item(),
            'trajectory_loss': traj_loss.item(),
            'confidence_reg': confidence_reg.item(),
        }
        
        return total_loss, loss_dict


def compute_ade_loss(predictions, targets):
    """
    Average Displacement Error loss.
    
    Args:
        predictions: Predicted trajectories (batch, agents, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        
    Returns:
        ade: Average displacement error
    """
    errors = torch.sqrt(torch.sum((predictions - targets) ** 2, dim=-1) + 1e-6)
    ade = errors.mean()
    return ade


def compute_fde_loss(predictions, targets):
    """
    Final Displacement Error loss.
    
    Args:
        predictions: Predicted trajectories (batch, agents, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        
    Returns:
        fde: Final displacement error
    """
    final_pred = predictions[:, :, -1, :]
    final_target = targets[:, :, -1, :]
    fde = torch.sqrt(torch.sum((final_pred - final_target) ** 2, dim=-1) + 1e-6).mean()
    return fde
