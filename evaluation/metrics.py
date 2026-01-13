"""
Evaluation metrics for trajectory prediction.

Implements standard metrics: ADE, FDE, minADE, minFDE, Miss Rate.
"""

import torch
import numpy as np


def compute_ade(predictions, targets, mask=None):
    """
    Compute Average Displacement Error.
    
    Args:
        predictions: Predicted trajectories (batch, agents, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        mask: Valid mask (batch, agents, future)
        
    Returns:
        ade: Average displacement error
    """
    # Compute L2 distance at each timestep
    errors = torch.sqrt(torch.sum((predictions - targets) ** 2, dim=-1) + 1e-6)
    
    # Apply mask if provided
    if mask is not None:
        errors = errors * mask
        ade = errors.sum() / mask.sum()
    else:
        ade = errors.mean()
    
    return ade.item()


def compute_fde(predictions, targets, mask=None):
    """
    Compute Final Displacement Error.
    
    Args:
        predictions: Predicted trajectories (batch, agents, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        mask: Valid mask (batch, agents, future)
        
    Returns:
        fde: Final displacement error
    """
    # Get final positions
    final_pred = predictions[:, :, -1, :]
    final_target = targets[:, :, -1, :]
    
    # Compute L2 distance
    fde = torch.sqrt(torch.sum((final_pred - final_target) ** 2, dim=-1) + 1e-6)
    
    # Apply mask if provided
    if mask is not None:
        final_mask = mask[:, :, -1]
        fde = (fde * final_mask).sum() / final_mask.sum()
    else:
        fde = fde.mean()
    
    return fde.item()


def compute_min_ade(predictions, targets, mask=None):
    """
    Compute minimum Average Displacement Error over all modes.
    
    Args:
        predictions: Predicted trajectories (batch, agents, n_modes, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        mask: Valid mask (batch, agents, future)
        
    Returns:
        min_ade: Minimum ADE across modes
    """
    batch_size, num_agents, n_modes, future_length, dim = predictions.shape
    
    # Expand targets
    targets_expanded = targets.unsqueeze(2)  # (batch, agents, 1, future, dim)
    
    # Compute errors for each mode
    errors = torch.sqrt(torch.sum((predictions - targets_expanded) ** 2, dim=-1) + 1e-6)
    
    # Apply mask if provided
    if mask is not None:
        mask_expanded = mask.unsqueeze(2)  # (batch, agents, 1, future)
        errors = errors * mask_expanded
        
        # Average over time (for each mode)
        ade_per_mode = errors.sum(dim=-1) / mask_expanded.sum(dim=-1).clamp(min=1)
    else:
        # Average over time
        ade_per_mode = errors.mean(dim=-1)  # (batch, agents, n_modes)
    
    # Take minimum over modes
    min_ade = ade_per_mode.min(dim=-1)[0].mean()
    
    return min_ade.item()


def compute_min_fde(predictions, targets, mask=None):
    """
    Compute minimum Final Displacement Error over all modes.
    
    Args:
        predictions: Predicted trajectories (batch, agents, n_modes, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        mask: Valid mask (batch, agents, future)
        
    Returns:
        min_fde: Minimum FDE across modes
    """
    # Get final positions
    final_pred = predictions[:, :, :, -1, :]  # (batch, agents, n_modes, dim)
    final_target = targets[:, :, -1, :]  # (batch, agents, dim)
    
    # Expand targets
    final_target_expanded = final_target.unsqueeze(2)  # (batch, agents, 1, dim)
    
    # Compute L2 distance for each mode
    fde_per_mode = torch.sqrt(
        torch.sum((final_pred - final_target_expanded) ** 2, dim=-1) + 1e-6
    )  # (batch, agents, n_modes)
    
    # Apply mask if provided
    if mask is not None:
        final_mask = mask[:, :, -1]  # (batch, agents)
        fde_per_mode = fde_per_mode * final_mask.unsqueeze(-1)
        min_fde = fde_per_mode.min(dim=-1)[0]
        min_fde = min_fde.sum() / final_mask.sum()
    else:
        # Take minimum over modes and average
        min_fde = fde_per_mode.min(dim=-1)[0].mean()
    
    return min_fde.item()


def compute_miss_rate(predictions, targets, threshold=2.0, mask=None):
    """
    Compute Miss Rate (percentage of predictions with FDE > threshold).
    
    Args:
        predictions: Predicted trajectories (batch, agents, n_modes, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        threshold: Distance threshold in meters
        mask: Valid mask (batch, agents, future)
        
    Returns:
        miss_rate: Miss rate (0 to 1)
    """
    # Get final positions
    final_pred = predictions[:, :, :, -1, :]  # (batch, agents, n_modes, dim)
    final_target = targets[:, :, -1, :]  # (batch, agents, dim)
    
    # Expand targets
    final_target_expanded = final_target.unsqueeze(2)
    
    # Compute FDE for each mode
    fde_per_mode = torch.sqrt(
        torch.sum((final_pred - final_target_expanded) ** 2, dim=-1) + 1e-6
    )  # (batch, agents, n_modes)
    
    # Get best mode
    min_fde = fde_per_mode.min(dim=-1)[0]  # (batch, agents)
    
    # Count misses (FDE > threshold)
    misses = (min_fde > threshold).float()
    
    # Apply mask if provided
    if mask is not None:
        final_mask = mask[:, :, -1]
        miss_rate = (misses * final_mask).sum() / final_mask.sum()
    else:
        miss_rate = misses.mean()
    
    return miss_rate.item()


def compute_metrics_at_timesteps(predictions, targets, timesteps, mask=None):
    """
    Compute ADE at specific timesteps.
    
    Args:
        predictions: Predicted trajectories (batch, agents, n_modes, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        timesteps: List of timestep indices
        mask: Valid mask
        
    Returns:
        metrics: Dictionary of metrics at each timestep
    """
    metrics = {}
    
    for t in timesteps:
        # Get predictions and targets up to timestep t
        pred_t = predictions[:, :, :, :t+1, :]
        target_t = targets[:, :, :t+1, :]
        mask_t = mask[:, :, :t+1] if mask is not None else None
        
        # Compute metrics
        ade_t = compute_min_ade(pred_t, target_t, mask_t)
        fde_t = compute_min_fde(pred_t, target_t, mask_t)
        
        metrics[f'ADE@{t}'] = ade_t
        metrics[f'FDE@{t}'] = fde_t
    
    return metrics


def compute_diversity_score(predictions):
    """
    Compute diversity score for multi-modal predictions.
    
    Measures the average distance between different modes.
    
    Args:
        predictions: Predicted trajectories (batch, agents, n_modes, future, dim)
        
    Returns:
        diversity: Diversity score
    """
    batch_size, num_agents, n_modes, future_length, dim = predictions.shape
    
    # Compute pairwise distances between modes
    diversity_scores = []
    
    for i in range(n_modes):
        for j in range(i+1, n_modes):
            # Distance between mode i and mode j
            diff = predictions[:, :, i, :, :] - predictions[:, :, j, :, :]
            dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-6).mean()
            diversity_scores.append(dist.item())
    
    if len(diversity_scores) == 0:
        return 0.0
    
    return np.mean(diversity_scores)


def compute_all_metrics(predictions, targets, confidences=None, mask=None):
    """
    Compute all standard metrics.
    
    Args:
        predictions: Predicted trajectories (batch, agents, n_modes, future, dim)
        targets: Ground truth trajectories (batch, agents, future, dim)
        confidences: Mode confidences (optional)
        mask: Valid mask
        
    Returns:
        metrics: Dictionary of all metrics
    """
    metrics = {
        'minADE': compute_min_ade(predictions, targets, mask),
        'minFDE': compute_min_fde(predictions, targets, mask),
        'MissRate@2m': compute_miss_rate(predictions, targets, 2.0, mask),
        'diversity': compute_diversity_score(predictions),
    }
    
    # Get best mode predictions
    if predictions.dim() == 5:  # Multi-modal
        # Find best mode based on ADE
        targets_expanded = targets.unsqueeze(2)
        errors = torch.sqrt(torch.sum((predictions - targets_expanded) ** 2, dim=-1) + 1e-6)
        ade_per_mode = errors.mean(dim=-1)
        best_mode_idx = ade_per_mode.argmin(dim=-1)
        
        # Select best mode
        batch_size, num_agents, _, future_length, dim = predictions.shape
        best_mode_idx_expanded = best_mode_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        best_mode_idx_expanded = best_mode_idx_expanded.expand(-1, -1, 1, future_length, dim)
        best_predictions = predictions.gather(2, best_mode_idx_expanded).squeeze(2)
    else:
        best_predictions = predictions
    
    # Compute single-mode metrics
    metrics['ADE'] = compute_ade(best_predictions, targets, mask)
    metrics['FDE'] = compute_fde(best_predictions, targets, mask)
    
    return metrics
