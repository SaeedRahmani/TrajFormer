"""
Data preprocessing utilities for trajectory data.

Includes normalization, feature extraction, and coordinate transformations.
"""

import numpy as np
import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.transforms import (
    agent_centric_transform, compute_heading, compute_velocity
)


def preprocess_trajectory(trajectory, reference_idx=-1, dt=0.5):
    """
    Preprocess trajectory data for model input.
    
    Converts to agent-centric coordinates and extracts features.
    
    Args:
        trajectory: Raw trajectory positions (num_agents, seq_len, 2)
        reference_idx: Index of reference timestep for agent-centric transform
        dt: Time interval between steps
        
    Returns:
        features: Preprocessed features (num_agents, seq_len, feature_dim)
                 Features: [x, y, vx, vy, heading, valid]
    """
    num_agents, seq_len, _ = trajectory.shape
    
    # Get reference for agent-centric transform (typically last observed timestep)
    ref_pos = trajectory[:, reference_idx, :]
    ref_heading = compute_heading(trajectory)[:, reference_idx]
    
    # Transform to agent-centric coordinates
    trajectory_centric = np.zeros_like(trajectory)
    for i in range(num_agents):
        trajectory_centric[i] = agent_centric_transform(
            trajectory[i], ref_pos[i], ref_heading[i]
        )
    
    # Compute velocity
    velocity = compute_velocity(trajectory_centric, dt)
    
    # Compute heading in agent-centric frame
    heading = compute_heading(trajectory_centric)
    
    # Stack features
    features = np.concatenate([
        trajectory_centric,  # x, y
        velocity,            # vx, vy
        heading[..., None],  # heading
    ], axis=-1)
    
    return features, ref_pos, ref_heading


def normalize_features(features, mean=None, std=None):
    """
    Normalize features to zero mean and unit variance.
    
    Args:
        features: Input features (..., feature_dim)
        mean: Feature means (if None, computed from data)
        std: Feature stds (if None, computed from data)
        
    Returns:
        normalized: Normalized features
        mean: Feature means
        std: Feature stds
    """
    if mean is None:
        mean = np.mean(features, axis=tuple(range(len(features.shape)-1)), keepdims=True)
    if std is None:
        std = np.std(features, axis=tuple(range(len(features.shape)-1)), keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)  # Avoid division by zero
    
    normalized = (features - mean) / std
    
    return normalized, mean, std


def denormalize_features(normalized, mean, std):
    """
    Denormalize features back to original scale.
    
    Args:
        normalized: Normalized features
        mean: Feature means
        std: Feature stds
        
    Returns:
        features: Denormalized features
    """
    return normalized * std + mean


def create_feature_vector(position, velocity, heading, agent_type, valid=True):
    """
    Create feature vector for a single agent at a single timestep.
    
    Args:
        position: Position (x, y)
        velocity: Velocity (vx, vy)
        heading: Heading angle
        agent_type: Agent type (0: vehicle, 1: pedestrian, 2: cyclist)
        valid: Whether the data is valid
        
    Returns:
        feature: Feature vector [x, y, vx, vy, heading, agent_type, valid]
    """
    return np.array([
        position[0],
        position[1],
        velocity[0],
        velocity[1],
        heading,
        agent_type,
        float(valid)
    ])


def pad_trajectories(trajectories, max_agents, pad_value=0.0):
    """
    Pad trajectories to fixed number of agents.
    
    Args:
        trajectories: List of trajectory arrays with varying numbers of agents
        max_agents: Maximum number of agents
        pad_value: Value to use for padding
        
    Returns:
        padded: Padded trajectories (num_samples, max_agents, seq_len, feature_dim)
        masks: Valid agent masks (num_samples, max_agents)
    """
    num_samples = len(trajectories)
    seq_len = trajectories[0].shape[1]
    feature_dim = trajectories[0].shape[2]
    
    padded = np.full((num_samples, max_agents, seq_len, feature_dim), 
                     pad_value, dtype=np.float32)
    masks = np.zeros((num_samples, max_agents), dtype=np.float32)
    
    for i, traj in enumerate(trajectories):
        num_agents = traj.shape[0]
        padded[i, :num_agents] = traj
        masks[i, :num_agents] = 1.0
    
    return padded, masks


def collate_fn(batch):
    """
    Custom collate function for batching trajectory data.
    
    Args:
        batch: List of samples from dataset
        
    Returns:
        batched: Dictionary of batched tensors
    """
    # Find max number of agents in this batch
    max_agents = max(sample['history'].shape[0] for sample in batch)
    
    # Prepare lists for each field
    histories = []
    futures = []
    history_masks = []
    future_masks = []
    agent_masks = []
    agent_types = []
    scenario_ids = []
    
    for sample in batch:
        num_agents = sample['history'].shape[0]
        history_len = sample['history'].shape[1]
        future_len = sample['future'].shape[1]
        feature_dim = sample['history'].shape[2]
        
        # Pad history
        history_padded = np.zeros((max_agents, history_len, feature_dim), dtype=np.float32)
        history_padded[:num_agents] = sample['history']
        histories.append(history_padded)
        
        # Pad future
        future_padded = np.zeros((max_agents, future_len, 2), dtype=np.float32)
        future_padded[:num_agents] = sample['future']
        futures.append(future_padded)
        
        # Pad masks
        history_mask = np.zeros((max_agents, history_len), dtype=np.float32)
        history_mask[:num_agents] = sample['history_mask']
        history_masks.append(history_mask)
        
        future_mask = np.zeros((max_agents, future_len), dtype=np.float32)
        future_mask[:num_agents] = sample['future_mask']
        future_masks.append(future_mask)
        
        # Agent mask
        agent_mask = np.zeros(max_agents, dtype=np.float32)
        agent_mask[:num_agents] = 1.0
        agent_masks.append(agent_mask)
        
        # Agent types
        agent_type = np.zeros(max_agents, dtype=np.int64)
        agent_type[:num_agents] = sample['agent_type']
        agent_types.append(agent_type)
        
        scenario_ids.append(sample['scenario_id'])
    
    # Stack into tensors
    return {
        'history': torch.from_numpy(np.stack(histories)),
        'future': torch.from_numpy(np.stack(futures)),
        'history_mask': torch.from_numpy(np.stack(history_masks)),
        'future_mask': torch.from_numpy(np.stack(future_masks)),
        'agent_mask': torch.from_numpy(np.stack(agent_masks)),
        'agent_type': torch.from_numpy(np.stack(agent_types)),
        'scenario_id': scenario_ids,
    }
