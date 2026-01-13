"""
Decoder modules for multi-modal trajectory prediction.

Implements MultiModalDecoder that generates K diverse future trajectories.
"""

import torch
import torch.nn as nn
from .attention import CrossAttention, FeedForward


class MultiModalDecoder(nn.Module):
    """
    Multi-modal decoder for generating K diverse trajectory predictions.
    
    Uses learnable mode queries that attend to encoded context to generate
    multiple plausible future trajectories.
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        n_layers: Number of decoder layers
        n_modes: Number of trajectory modes (K)
        future_length: Number of future timesteps to predict
        dropout: Dropout rate
        output_dim: Output feature dimension (default: 2 for x, y)
    """
    
    def __init__(self, d_model, n_heads, n_layers, n_modes, future_length, 
                 dropout=0.1, output_dim=2):
        super().__init__()
        
        self.d_model = d_model
        self.n_modes = n_modes
        self.future_length = future_length
        self.output_dim = output_dim
        
        # Learnable mode queries (one per mode)
        self.mode_queries = nn.Parameter(torch.randn(n_modes, d_model))
        
        # Temporal embeddings for future timesteps
        self.temporal_embedding = nn.Embedding(future_length, d_model)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Output heads
        self.trajectory_head = nn.Linear(d_model, output_dim)
        self.confidence_head = nn.Linear(d_model, 1)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, encoded_context, context_mask=None):
        """
        Generate multi-modal trajectory predictions.
        
        Args:
            encoded_context: Encoded trajectory context (batch_size, num_agents, seq_len, d_model)
            context_mask: Valid mask for context (batch_size, num_agents, seq_len)
            
        Returns:
            trajectories: Predicted trajectories (batch_size, num_agents, n_modes, future_length, output_dim)
            confidences: Mode confidences (batch_size, num_agents, n_modes)
        """
        batch_size, num_agents, seq_len, _ = encoded_context.shape
        
        # Use last timestep as context summary for each agent
        # Shape: (batch_size, num_agents, d_model)
        agent_context = encoded_context[:, :, -1, :]
        
        # Expand mode queries for batch and agents
        # Shape: (batch_size, num_agents, n_modes, d_model)
        mode_queries = self.mode_queries.unsqueeze(0).unsqueeze(0).expand(
            batch_size, num_agents, -1, -1
        )
        
        # Reshape for processing
        mode_queries = mode_queries.reshape(batch_size * num_agents, self.n_modes, self.d_model)
        agent_context_flat = agent_context.reshape(batch_size * num_agents, 1, self.d_model)
        
        # Apply decoder layers with cross-attention to context
        for layer in self.layers:
            mode_queries = layer(mode_queries, agent_context_flat)
        
        # Generate future trajectories for each mode
        trajectories_list = []
        for t in range(self.future_length):
            # Add temporal embedding
            time_idx = torch.full((batch_size * num_agents, self.n_modes), t, 
                                 dtype=torch.long, device=mode_queries.device)
            time_emb = self.temporal_embedding(time_idx)
            
            # Predict position at this timestep
            query_t = mode_queries + time_emb
            pred_t = self.trajectory_head(query_t)  # (batch*agents, n_modes, output_dim)
            trajectories_list.append(pred_t)
        
        # Stack trajectories
        # Shape: (batch*agents, n_modes, future_length, output_dim)
        trajectories = torch.stack(trajectories_list, dim=2)
        
        # Predict mode confidences
        confidences = self.confidence_head(mode_queries).squeeze(-1)  # (batch*agents, n_modes)
        confidences = torch.softmax(confidences, dim=-1)
        
        # Reshape back
        trajectories = trajectories.view(batch_size, num_agents, self.n_modes, 
                                        self.future_length, self.output_dim)
        confidences = confidences.view(batch_size, num_agents, self.n_modes)
        
        return trajectories, confidences


class DecoderLayer(nn.Module):
    """
    Single decoder layer with cross-attention and feed-forward network.
    """
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.cross_attention = CrossAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, dropout=dropout)
        
    def forward(self, query, key_value, mask=None):
        """
        Args:
            query: Query tensor (batch_size, n_modes, d_model)
            key_value: Context tensor (batch_size, context_len, d_model)
            mask: Attention mask
            
        Returns:
            output: Decoded tensor (batch_size, n_modes, d_model)
        """
        query, _ = self.cross_attention(query, key_value, mask)
        query = self.feed_forward(query)
        return query


class AutoregressiveDecoder(nn.Module):
    """
    Autoregressive decoder that generates trajectories step-by-step.
    
    Alternative to the parallel decoder, generates future positions sequentially.
    """
    
    def __init__(self, d_model, n_heads, n_layers, n_modes, future_length,
                 dropout=0.1, output_dim=2):
        super().__init__()
        
        self.d_model = d_model
        self.n_modes = n_modes
        self.future_length = future_length
        self.output_dim = output_dim
        
        # Mode queries
        self.mode_queries = nn.Parameter(torch.randn(n_modes, d_model))
        
        # Input projection for previous prediction
        self.input_projection = nn.Linear(output_dim, d_model)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Output heads
        self.trajectory_head = nn.Linear(d_model, output_dim)
        self.confidence_head = nn.Linear(d_model, 1)
        
    def forward(self, encoded_context, context_mask=None, teacher_forcing=None):
        """
        Generate trajectories autoregressively.
        
        Args:
            encoded_context: Encoded context (batch_size, num_agents, seq_len, d_model)
            context_mask: Valid mask
            teacher_forcing: Ground truth for teacher forcing during training
                            (batch_size, num_agents, future_length, output_dim)
            
        Returns:
            trajectories: Predicted trajectories
            confidences: Mode confidences
        """
        batch_size, num_agents, _, _ = encoded_context.shape
        device = encoded_context.device
        
        # Get context summary
        agent_context = encoded_context[:, :, -1, :]
        agent_context_flat = agent_context.reshape(batch_size * num_agents, 1, self.d_model)
        
        # Initialize mode queries
        mode_queries = self.mode_queries.unsqueeze(0).unsqueeze(0).expand(
            batch_size, num_agents, -1, -1
        ).reshape(batch_size * num_agents, self.n_modes, self.d_model)
        
        # Initialize previous prediction (start from origin)
        prev_pred = torch.zeros(batch_size * num_agents, self.n_modes, self.output_dim, 
                               device=device)
        
        trajectories = []
        for t in range(self.future_length):
            # Project previous prediction
            prev_emb = self.input_projection(prev_pred)
            
            # Update queries with previous prediction
            query = mode_queries + prev_emb
            
            # Apply decoder layers
            for layer in self.layers:
                query = layer(query, agent_context_flat)
            
            # Predict next position
            pred_t = self.trajectory_head(query)
            trajectories.append(pred_t)
            
            # Update previous prediction
            if teacher_forcing is not None and t < self.future_length - 1:
                # Use ground truth
                prev_pred = teacher_forcing[:, :, t, :].reshape(
                    batch_size * num_agents, 1, self.output_dim
                ).expand(-1, self.n_modes, -1)
            else:
                # Use prediction
                prev_pred = pred_t
        
        # Stack trajectories
        trajectories = torch.stack(trajectories, dim=2)
        
        # Predict confidences
        confidences = self.confidence_head(mode_queries).squeeze(-1)
        confidences = torch.softmax(confidences, dim=-1)
        
        # Reshape
        trajectories = trajectories.view(batch_size, num_agents, self.n_modes,
                                        self.future_length, self.output_dim)
        confidences = confidences.view(batch_size, num_agents, self.n_modes)
        
        return trajectories, confidences
