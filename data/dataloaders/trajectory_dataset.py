"""
PyTorch Dataset for trajectory prediction.

Handles loading and batching of trajectory data.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataloaders.preprocessing import preprocess_trajectory, create_feature_vector
from utils.transforms import compute_velocity, compute_heading


class TrajectoryDataset(Dataset):
    """
    Dataset for trajectory prediction.
    
    Args:
        scenarios: List of scenario dictionaries
        history_length: Number of historical timesteps
        future_length: Number of future timesteps
        dt: Time interval between timesteps
    """
    
    def __init__(self, scenarios, history_length=4, future_length=12, dt=0.5):
        self.scenarios = scenarios
        self.history_length = history_length
        self.future_length = future_length
        self.dt = dt
    
    def __len__(self):
        return len(self.scenarios)
    
    def __getitem__(self, idx):
        """
        Get a single scenario.
        
        Returns:
            sample: Dictionary containing:
                - 'history': Historical features (num_agents, history_length, feature_dim)
                - 'future': Future positions (num_agents, future_length, 2)
                - 'history_mask': Valid mask for history (num_agents, history_length)
                - 'future_mask': Valid mask for future (num_agents, future_length)
                - 'agent_type': Agent types (num_agents,)
                - 'scenario_id': Scenario identifier
        """
        scenario = self.scenarios[idx]
        
        # Extract data
        trajectories = scenario['trajectories']  # (num_agents, total_timesteps, 2)
        agent_types = scenario['agent_types']    # (num_agents,)
        scenario_id = scenario['scenario_id']
        
        num_agents = trajectories.shape[0]
        
        # Split into history and future
        history_traj = trajectories[:, :self.history_length, :]
        future_traj = trajectories[:, self.history_length:self.history_length+self.future_length, :]
        
        # Compute features for history
        history_features = self._extract_features(history_traj, agent_types)
        
        # Create masks (all valid for synthetic data)
        history_mask = np.ones((num_agents, self.history_length), dtype=np.float32)
        future_mask = np.ones((num_agents, self.future_length), dtype=np.float32)
        
        return {
            'history': history_features,
            'future': future_traj,
            'history_mask': history_mask,
            'future_mask': future_mask,
            'agent_type': agent_types,
            'scenario_id': scenario_id,
        }
    
    def _extract_features(self, trajectories, agent_types):
        """
        Extract features from raw trajectory positions.
        
        Args:
            trajectories: Position trajectories (num_agents, seq_len, 2)
            agent_types: Agent type indices (num_agents,)
            
        Returns:
            features: Feature tensor (num_agents, seq_len, feature_dim)
                     Features: [x, y, vx, vy, heading, agent_type, valid]
        """
        num_agents, seq_len, _ = trajectories.shape
        
        # Compute velocity
        velocity = np.diff(trajectories, axis=1, prepend=trajectories[:, :1, :]) / self.dt
        
        # Compute heading from velocity
        heading = np.arctan2(velocity[:, :, 1], velocity[:, :, 0])
        
        # Stack features
        features = np.zeros((num_agents, seq_len, 7), dtype=np.float32)
        features[:, :, 0:2] = trajectories      # x, y
        features[:, :, 2:4] = velocity          # vx, vy
        features[:, :, 4] = heading             # heading
        features[:, :, 5] = agent_types[:, None]  # agent_type
        features[:, :, 6] = 1.0                 # valid
        
        return features


class TrajectoryDatasetFromFile(Dataset):
    """
    Dataset that loads scenarios from a saved file.
    
    Args:
        filepath: Path to saved scenarios file
        history_length: Number of historical timesteps
        future_length: Number of future timesteps
        dt: Time interval between timesteps
    """
    
    def __init__(self, filepath, history_length=4, future_length=12, dt=0.5):
        self.scenarios = np.load(filepath, allow_pickle=True)
        self.history_length = history_length
        self.future_length = future_length
        self.dt = dt
        
        # Wrap in TrajectoryDataset
        self.dataset = TrajectoryDataset(
            self.scenarios, history_length, future_length, dt
        )
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]
