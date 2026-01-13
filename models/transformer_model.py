"""
Main Trajectory Transformer Model

Combines encoder and decoder for end-to-end trajectory prediction.
"""

import torch
import torch.nn as nn
from .encoders import TrajectoryEncoder, SocialEncoder
from .decoders import MultiModalDecoder


class TrajectoryTransformer(nn.Module):
    """
    Transformer-based trajectory prediction model.
    
    Architecture:
    1. TrajectoryEncoder: Encodes historical trajectories with temporal attention
    2. SocialEncoder: Models agent-agent interactions
    3. MultiModalDecoder: Generates K diverse future trajectories
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        n_encoder_layers: Number of encoder layers
        n_decoder_layers: Number of decoder layers
        n_modes: Number of trajectory modes (K)
        history_length: Number of historical timesteps
        future_length: Number of future timesteps to predict
        dropout: Dropout rate
        input_dim: Input feature dimension
        output_dim: Output feature dimension (typically 2 for x,y)
        max_agents: Maximum number of agents per scene
    """
    
    def __init__(
        self,
        d_model=256,
        n_heads=8,
        n_encoder_layers=4,
        n_decoder_layers=4,
        n_modes=6,
        history_length=4,
        future_length=12,
        dropout=0.1,
        input_dim=7,
        output_dim=2,
        max_agents=32,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_modes = n_modes
        self.history_length = history_length
        self.future_length = future_length
        self.max_agents = max_agents
        
        # Trajectory encoder
        self.trajectory_encoder = TrajectoryEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_encoder_layers,
            dropout=dropout,
            input_dim=input_dim
        )
        
        # Social encoder (fewer layers)
        self.social_encoder = SocialEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=2,  # Fewer layers for agent interactions
            dropout=dropout
        )
        
        # Multi-modal decoder
        self.decoder = MultiModalDecoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_decoder_layers,
            n_modes=n_modes,
            future_length=future_length,
            dropout=dropout,
            output_dim=output_dim
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, batch):
        """
        Forward pass for trajectory prediction.
        
        Args:
            batch: Dictionary containing:
                - 'history': Historical trajectories (batch_size, num_agents, history_length, input_dim)
                - 'history_mask': Valid mask (batch_size, num_agents, history_length)
                - 'agent_mask': Agent valid mask (batch_size, num_agents)
                
        Returns:
            predictions: Dictionary containing:
                - 'trajectories': Predicted trajectories (batch_size, num_agents, n_modes, future_length, output_dim)
                - 'confidences': Mode confidences (batch_size, num_agents, n_modes)
        """
        history = batch['history']
        history_mask = batch.get('history_mask', None)
        agent_mask = batch.get('agent_mask', None)
        
        # Encode trajectories
        # Shape: (batch_size, num_agents, history_length, d_model)
        encoded_trajectories = self.trajectory_encoder(history, history_mask)
        
        # Get agent-level features (use last timestep or mean pooling)
        if history_mask is not None:
            # Masked mean pooling
            mask_expanded = history_mask.unsqueeze(-1)  # (batch, agents, seq, 1)
            sum_features = (encoded_trajectories * mask_expanded).sum(dim=2)
            count = mask_expanded.sum(dim=2).clamp(min=1)
            agent_features = sum_features / count  # (batch, agents, d_model)
        else:
            # Simple mean pooling
            agent_features = encoded_trajectories.mean(dim=2)
        
        # Apply social encoding
        # Shape: (batch_size, num_agents, d_model)
        social_features = self.social_encoder(agent_features, agent_mask)
        
        # Expand back to sequence for decoder
        # Shape: (batch_size, num_agents, history_length, d_model)
        social_features_expanded = social_features.unsqueeze(2).expand_as(encoded_trajectories)
        
        # Combine trajectory and social features
        combined_features = encoded_trajectories + social_features_expanded
        
        # Decode to future trajectories
        trajectories, confidences = self.decoder(combined_features, history_mask)
        
        return {
            'trajectories': trajectories,
            'confidences': confidences
        }
    
    def predict(self, batch, return_confidences=True):
        """
        Inference mode prediction.
        
        Args:
            batch: Input batch
            return_confidences: Whether to return mode confidences
            
        Returns:
            predictions: Predicted trajectories and optionally confidences
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(batch)
        
        if return_confidences:
            return outputs
        else:
            return outputs['trajectories']
    
    def get_best_mode(self, batch):
        """
        Get the most confident trajectory mode for each agent.
        
        Args:
            batch: Input batch
            
        Returns:
            best_trajectories: Best trajectory per agent (batch_size, num_agents, future_length, output_dim)
        """
        outputs = self.predict(batch)
        trajectories = outputs['trajectories']
        confidences = outputs['confidences']
        
        # Get best mode index
        best_mode_idx = confidences.argmax(dim=-1)  # (batch_size, num_agents)
        
        # Select best trajectory
        batch_size, num_agents, _, future_length, output_dim = trajectories.shape
        
        # Expand indices for gathering
        best_mode_idx = best_mode_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        best_mode_idx = best_mode_idx.expand(-1, -1, 1, future_length, output_dim)
        
        # Gather best trajectories
        best_trajectories = trajectories.gather(2, best_mode_idx).squeeze(2)
        
        return best_trajectories
    
    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
