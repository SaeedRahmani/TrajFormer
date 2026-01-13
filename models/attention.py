"""
Multi-Head Attention Module for Trajectory Prediction

Implements self-attention and cross-attention mechanisms for processing
agent trajectories and interactions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism with scaled dot-product attention.
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        dropout: Dropout rate
    """
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Linear projections for Q, K, V
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        
        # Output projection
        self.out_linear = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, query, key, value, mask=None):
        """
        Forward pass for multi-head attention.
        
        Args:
            query: Query tensor (batch_size, seq_len_q, d_model)
            key: Key tensor (batch_size, seq_len_k, d_model)
            value: Value tensor (batch_size, seq_len_v, d_model)
            mask: Attention mask (batch_size, seq_len_q, seq_len_k) or broadcastable
            
        Returns:
            output: Attention output (batch_size, seq_len_q, d_model)
            attention_weights: Attention weights (batch_size, n_heads, seq_len_q, seq_len_k)
        """
        batch_size = query.size(0)
        
        # Linear projections and reshape to (batch_size, n_heads, seq_len, d_k)
        Q = self.q_linear(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_linear(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_linear(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Apply mask if provided
        if mask is not None:
            # Expand mask for heads if needed
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (batch_size, 1, seq_len_q, seq_len_k)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape and apply output projection
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.out_linear(context)
        
        return output, attention_weights


class SelfAttention(nn.Module):
    """
    Self-Attention layer with residual connection and layer normalization.
    """
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Attention mask
            
        Returns:
            output: Self-attention output (batch_size, seq_len, d_model)
        """
        attn_output, attn_weights = self.attention(x, x, x, mask)
        x = x + self.dropout(attn_output)
        x = self.norm(x)
        return x, attn_weights


class CrossAttention(nn.Module):
    """
    Cross-Attention layer with residual connection and layer normalization.
    """
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key_value, mask=None):
        """
        Args:
            query: Query tensor (batch_size, seq_len_q, d_model)
            key_value: Key and value tensor (batch_size, seq_len_kv, d_model)
            mask: Attention mask
            
        Returns:
            output: Cross-attention output (batch_size, seq_len_q, d_model)
        """
        attn_output, attn_weights = self.attention(query, key_value, key_value, mask)
        query = query + self.dropout(attn_output)
        query = self.norm(query)
        return query, attn_weights


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network with residual connection.
    """
    
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
            
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            
        Returns:
            output: Feed-forward output (batch_size, seq_len, d_model)
        """
        ff_output = self.linear2(self.dropout(F.relu(self.linear1(x))))
        x = x + self.dropout(ff_output)
        x = self.norm(x)
        return x
