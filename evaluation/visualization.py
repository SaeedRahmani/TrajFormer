"""
Visualization utilities for trajectory prediction.

Includes plotting trajectories, attention maps, and metrics.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os


def visualize_trajectories(history, predictions, targets, confidences=None, 
                          save_path=None, show_confidences=True, max_agents=5):
    """
    Visualize historical trajectories, predictions, and ground truth.
    
    Args:
        history: Historical trajectories (num_agents, history_length, 2)
        predictions: Predicted trajectories (num_agents, n_modes, future_length, 2)
        targets: Ground truth future trajectories (num_agents, future_length, 2)
        confidences: Mode confidences (num_agents, n_modes)
        save_path: Path to save figure
        show_confidences: Whether to show confidence values
        max_agents: Maximum number of agents to visualize
    """
    num_agents = min(history.shape[0], max_agents)
    n_modes = predictions.shape[1] if predictions.ndim == 4 else 1
    
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Color palette
    colors = plt.cm.tab10(np.linspace(0, 1, num_agents))
    
    for i in range(num_agents):
        color = colors[i]
        
        # Plot historical trajectory
        ax.plot(history[i, :, 0], history[i, :, 1], 
               'o-', color=color, linewidth=2, markersize=6,
               label=f'Agent {i} History' if i < 3 else '')
        
        # Plot ground truth future
        ax.plot(targets[i, :, 0], targets[i, :, 1],
               's-', color=color, linewidth=2, markersize=4,
               alpha=0.7, label=f'Agent {i} GT' if i < 3 else '')
        
        # Plot predictions (all modes)
        if predictions.ndim == 4:  # Multi-modal
            for mode in range(n_modes):
                alpha = confidences[i, mode] if confidences is not None else 0.3
                linestyle = '--' if mode > 0 else '-'
                ax.plot(predictions[i, mode, :, 0], predictions[i, mode, :, 1],
                       linestyle, color=color, linewidth=1.5, 
                       alpha=max(0.3, alpha),
                       label=f'Agent {i} Mode {mode}' if i == 0 else '')
                
                # Show confidence as text
                if show_confidences and confidences is not None and mode == 0:
                    final_pos = predictions[i, mode, -1, :]
                    ax.text(final_pos[0], final_pos[1], 
                           f'{confidences[i, mode]:.2f}',
                           fontsize=8, color=color)
        else:  # Single mode
            ax.plot(predictions[i, :, 0], predictions[i, :, 1],
                   '--', color=color, linewidth=1.5, alpha=0.7,
                   label=f'Agent {i} Pred' if i < 3 else '')
        
        # Mark start and end positions
        ax.plot(history[i, -1, 0], history[i, -1, 1], 
               'o', color=color, markersize=10, markeredgecolor='black', 
               markeredgewidth=2)
        ax.plot(targets[i, -1, 0], targets[i, -1, 1],
               '*', color=color, markersize=15, markeredgecolor='black',
               markeredgewidth=1.5)
    
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title('Trajectory Prediction Visualization', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    ax.legend(loc='upper right', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_scenario_batch(batch, predictions, num_scenarios=4, save_dir=None):
    """
    Visualize multiple scenarios from a batch.
    
    Args:
        batch: Batch dictionary with history, future, etc.
        predictions: Model predictions dictionary
        num_scenarios: Number of scenarios to visualize
        save_dir: Directory to save figures
    """
    history = batch['history'].cpu().numpy()
    future = batch['future'].cpu().numpy()
    pred_traj = predictions['trajectories'].cpu().numpy()
    confidences = predictions['confidences'].cpu().numpy()
    
    batch_size = history.shape[0]
    num_scenarios = min(num_scenarios, batch_size)
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    for i in range(num_scenarios):
        # Extract positions (x, y) from features
        history_pos = history[i, :, :, 0:2]
        future_pos = future[i]
        pred_pos = pred_traj[i]
        conf = confidences[i]
        
        save_path = os.path.join(save_dir, f'scenario_{i}.png') if save_dir else None
        visualize_trajectories(history_pos, pred_pos, future_pos, conf, save_path)


def plot_metrics(train_metrics, val_metrics, save_path=None):
    """
    Plot training and validation metrics over epochs.
    
    Args:
        train_metrics: Dictionary of training metrics per epoch
        val_metrics: Dictionary of validation metrics per epoch
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    # Plot loss
    axes[0].plot(train_metrics['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(val_metrics['loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot ADE
    axes[1].plot(val_metrics['ade'], label='Val minADE', linewidth=2, color='orange')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('minADE (m)')
    axes[1].set_title('Validation minADE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Plot FDE
    axes[2].plot(val_metrics['fde'], label='Val minFDE', linewidth=2, color='green')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('minFDE (m)')
    axes[2].set_title('Validation minFDE')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # Plot Miss Rate
    axes[3].plot(val_metrics['miss_rate'], label='Val Miss Rate', linewidth=2, color='red')
    axes[3].set_xlabel('Epoch')
    axes[3].set_ylabel('Miss Rate')
    axes[3].set_title('Validation Miss Rate (@2m)')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved metrics plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_error_distribution(errors, save_path=None):
    """
    Plot distribution of prediction errors.
    
    Args:
        errors: Array of errors
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histogram
    axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Error (m)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Error Distribution')
    axes[0].grid(True, alpha=0.3)
    
    # Cumulative distribution
    sorted_errors = np.sort(errors)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    axes[1].plot(sorted_errors, cumulative, linewidth=2)
    axes[1].set_xlabel('Error (m)')
    axes[1].set_ylabel('Cumulative Probability')
    axes[1].set_title('Cumulative Error Distribution')
    axes[1].grid(True, alpha=0.3)
    
    # Add percentile lines
    for percentile in [50, 90, 95]:
        value = np.percentile(errors, percentile)
        axes[1].axvline(value, color='red', linestyle='--', alpha=0.5,
                       label=f'{percentile}th: {value:.2f}m')
    axes[1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved error distribution to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_attention_weights(attention_weights, save_path=None):
    """
    Visualize attention weights as heatmap.
    
    Args:
        attention_weights: Attention weight matrix (seq_len, seq_len)
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(attention_weights, cmap='viridis', aspect='auto')
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')
    ax.set_title('Attention Weights')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()
