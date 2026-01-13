"""
Encoder modules for trajectory prediction.

Includes TrajectoryEncoder for temporal encoding of agent histories.
"""

import torch
import torch.nn as nn
import math
from .attention import SelfAttention, FeedForward


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal sequences.
    """
    
    def __init__(self, d_model, max_len=100):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            
        Returns:
            x with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return x


class TrajectoryEncoder(nn.Module):
    """
    Encoder for agent trajectory histories.
    
    Encodes historical trajectories with temporal attention and positional encoding.
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        n_layers: Number of encoder layers
        dropout: Dropout rate
        input_dim: Input feature dimension (default: 7 for x, y, vx, vy, heading, agent_type, valid)
    """
    
    def __init__(self, d_model, n_heads, n_layers, dropout=0.1, input_dim=7):
        super().__init__()
        
        self.d_model = d_model
        self.input_dim = input_dim
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        Encode trajectory sequences.
        
        Args:
            x: Input trajectories (batch_size, num_agents, seq_len, input_dim)
            mask: Valid mask (batch_size, num_agents, seq_len)
            
        Returns:
            encoded: Encoded trajectories (batch_size, num_agents, seq_len, d_model)
        """
        batch_size, num_agents, seq_len, _ = x.shape
        
        # Reshape to process all agents together
        x = x.view(batch_size * num_agents, seq_len, self.input_dim)
        
        # Project input features to model dimension
        x = self.input_projection(x)
        x = self.dropout(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Prepare attention mask
        if mask is not None:
            mask = mask.view(batch_size * num_agents, seq_len)
            # Create attention mask: (batch*agents, 1, seq_len, seq_len)
            attn_mask = mask.unsqueeze(1).unsqueeze(2) * mask.unsqueeze(1).unsqueeze(3)
        else:
            attn_mask = None
        
        # Apply encoder layers
        for layer in self.layers:
            x = layer(x, attn_mask)
        
        # Reshape back to separate agents
        x = x.view(batch_size, num_agents, seq_len, self.d_model)
        
        return x


class EncoderLayer(nn.Module):
    """
    Single encoder layer with self-attention and feed-forward network.
    """
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.self_attention = SelfAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, dropout=dropout)
        
    def forward(self, x, mask=None):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Attention mask
            
        Returns:
            output: Encoded tensor (batch_size, seq_len, d_model)
        """
        x, _ = self.self_attention(x, mask)
        x = self.feed_forward(x)
        return x


class SocialEncoder(nn.Module):
    """
    Encoder for modeling social interactions between agents.
    
    Uses cross-attention to model agent-to-agent interactions.
    """
    
    def __init__(self, d_model, n_heads, n_layers, dropout=0.1):
        super().__init__()
        
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
    def forward(self, x, mask=None):
        """
        Encode social interactions.
        
        Args:
            x: Agent features (batch_size, num_agents, d_model)
            mask: Agent valid mask (batch_size, num_agents)
            
        Returns:
            encoded: Socially-aware agent features (batch_size, num_agents, d_model)
        """
        # Prepare attention mask for agent interactions
        if mask is not None:
            # Create attention mask: (batch, 1, num_agents, num_agents)
            attn_mask = mask.unsqueeze(1).unsqueeze(2) * mask.unsqueeze(1).unsqueeze(3)
        else:
            attn_mask = None
        
        # Apply encoder layers
        for layer in self.layers:
            x = layer(x, attn_mask)
        
        return x
