"""
Utility functions for coordinate transformations.

Includes rotation, translation, and agent-centric transformations.
"""

import torch
import numpy as np


def rotate_trajectory(trajectory, angle):
    """
    Rotate trajectory by given angle.
    
    Args:
        trajectory: Trajectory tensor (..., 2) with (x, y) coordinates
        angle: Rotation angle in radians
        
    Returns:
        rotated: Rotated trajectory
    """
    cos_a = np.cos(angle) if isinstance(angle, (int, float)) else torch.cos(angle)
    sin_a = np.sin(angle) if isinstance(angle, (int, float)) else torch.sin(angle)
    
    if isinstance(trajectory, np.ndarray):
        rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        rotated = np.matmul(trajectory, rotation_matrix.T)
    else:
        rotation_matrix = torch.tensor([[cos_a, -sin_a], [sin_a, cos_a]], 
                                       dtype=trajectory.dtype, device=trajectory.device)
        rotated = torch.matmul(trajectory, rotation_matrix.T)
    
    return rotated


def translate_trajectory(trajectory, offset):
    """
    Translate trajectory by given offset.
    
    Args:
        trajectory: Trajectory tensor (..., 2)
        offset: Translation offset (x, y)
        
    Returns:
        translated: Translated trajectory
    """
    return trajectory - offset


def agent_centric_transform(trajectory, reference_position, reference_heading):
    """
    Transform trajectory to agent-centric coordinate frame.
    
    The reference agent is placed at origin with heading aligned to x-axis.
    
    Args:
        trajectory: Trajectory tensor (..., 2) with (x, y) coordinates
        reference_position: Reference position (x, y)
        reference_heading: Reference heading in radians
        
    Returns:
        transformed: Agent-centric trajectory
    """
    # Translate to origin
    translated = translate_trajectory(trajectory, reference_position)
    
    # Rotate to align heading with x-axis
    rotated = rotate_trajectory(translated, -reference_heading)
    
    return rotated


def inverse_agent_centric_transform(trajectory, reference_position, reference_heading):
    """
    Transform trajectory from agent-centric back to world coordinates.
    
    Args:
        trajectory: Agent-centric trajectory (..., 2)
        reference_position: Reference position (x, y)
        reference_heading: Reference heading in radians
        
    Returns:
        transformed: World-coordinate trajectory
    """
    # Rotate back
    rotated = rotate_trajectory(trajectory, reference_heading)
    
    # Translate back
    if isinstance(trajectory, np.ndarray):
        translated = rotated + reference_position
    else:
        translated = rotated + reference_position
    
    return translated


def compute_heading(trajectory):
    """
    Compute heading angle from trajectory.
    
    Args:
        trajectory: Trajectory tensor (..., seq_len, 2)
        
    Returns:
        heading: Heading angles (..., seq_len) in radians
    """
    if isinstance(trajectory, np.ndarray):
        # Compute velocity
        velocity = np.diff(trajectory, axis=-2, prepend=trajectory[..., :1, :])
        # Compute heading from velocity
        heading = np.arctan2(velocity[..., 1], velocity[..., 0])
    else:
        # Compute velocity
        velocity = torch.diff(trajectory, dim=-2, prepend=trajectory[..., :1, :])
        # Compute heading from velocity
        heading = torch.atan2(velocity[..., 1], velocity[..., 0])
    
    return heading


def compute_velocity(trajectory, dt=0.5):
    """
    Compute velocity from trajectory positions.
    
    Args:
        trajectory: Trajectory positions (..., seq_len, 2)
        dt: Time interval between steps
        
    Returns:
        velocity: Velocity (..., seq_len, 2)
    """
    if isinstance(trajectory, np.ndarray):
        velocity = np.diff(trajectory, axis=-2, prepend=trajectory[..., :1, :]) / dt
    else:
        velocity = torch.diff(trajectory, dim=-2, prepend=trajectory[..., :1, :]) / dt
    
    return velocity


def normalize_angle(angle):
    """
    Normalize angle to [-pi, pi].
    
    Args:
        angle: Angle in radians
        
    Returns:
        normalized: Normalized angle
    """
    if isinstance(angle, np.ndarray):
        return np.arctan2(np.sin(angle), np.cos(angle))
    else:
        return torch.atan2(torch.sin(angle), torch.cos(angle))
