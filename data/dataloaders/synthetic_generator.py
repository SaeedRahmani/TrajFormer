"""
Synthetic trajectory data generator.

Generates realistic multi-agent trajectories for training and testing.
"""

import numpy as np
from typing import List, Tuple


class SyntheticTrajectoryGenerator:
    """
    Generate synthetic multi-agent trajectory scenarios.
    
    Creates realistic trajectories with different motion patterns:
    - Linear motion (constant velocity)
    - Circular motion (turning)
    - Stop-and-go
    - Interactive scenarios (following, crossing, etc.)
    
    Args:
        dt: Time interval between timesteps (seconds)
        scene_size: Size of the scene (meters)
        agent_types: List of agent type names
    """
    
    def __init__(self, dt=0.5, scene_size=50.0, agent_types=['vehicle', 'pedestrian', 'cyclist']):
        self.dt = dt
        self.scene_size = scene_size
        self.agent_types = agent_types
        self.rng = np.random.RandomState()
    
    def set_seed(self, seed):
        """Set random seed for reproducibility."""
        self.rng = np.random.RandomState(seed)
    
    def generate_scenario(self, num_agents, total_timesteps, history_length):
        """
        Generate a complete scenario with multiple agents.
        
        Args:
            num_agents: Number of agents in the scenario
            total_timesteps: Total number of timesteps (history + future)
            history_length: Number of historical timesteps
            
        Returns:
            scenario: Dictionary containing trajectory data
        """
        trajectories = []
        agent_types = []
        
        for _ in range(num_agents):
            # Random agent type
            agent_type = self.rng.randint(0, len(self.agent_types))
            agent_types.append(agent_type)
            
            # Generate trajectory based on random motion pattern
            pattern = self.rng.choice(['linear', 'circular', 'interactive', 'stop_go'])
            trajectory = self._generate_trajectory(pattern, total_timesteps, agent_type)
            trajectories.append(trajectory)
        
        trajectories = np.array(trajectories)  # (num_agents, total_timesteps, 2)
        agent_types = np.array(agent_types)
        
        return {
            'trajectories': trajectories,
            'agent_types': agent_types,
            'history_length': history_length,
            'future_length': total_timesteps - history_length,
        }
    
    def _generate_trajectory(self, pattern, num_timesteps, agent_type):
        """
        Generate a single agent trajectory with specified pattern.
        
        Args:
            pattern: Motion pattern ('linear', 'circular', 'interactive', 'stop_go')
            num_timesteps: Number of timesteps
            agent_type: Type of agent (0: vehicle, 1: pedestrian, 2: cyclist)
            
        Returns:
            trajectory: Trajectory positions (num_timesteps, 2)
        """
        # Speed ranges based on agent type
        if agent_type == 0:  # vehicle
            speed_range = (5.0, 15.0)  # m/s
        elif agent_type == 1:  # pedestrian
            speed_range = (0.5, 2.0)  # m/s
        else:  # cyclist
            speed_range = (3.0, 8.0)  # m/s
        
        if pattern == 'linear':
            return self._linear_trajectory(num_timesteps, speed_range)
        elif pattern == 'circular':
            return self._circular_trajectory(num_timesteps, speed_range)
        elif pattern == 'stop_go':
            return self._stop_go_trajectory(num_timesteps, speed_range)
        else:  # interactive
            return self._interactive_trajectory(num_timesteps, speed_range)
    
    def _linear_trajectory(self, num_timesteps, speed_range):
        """Generate linear (constant velocity) trajectory."""
        # Random starting position
        start_x = self.rng.uniform(-self.scene_size/2, self.scene_size/2)
        start_y = self.rng.uniform(-self.scene_size/2, self.scene_size/2)
        
        # Random velocity
        speed = self.rng.uniform(*speed_range)
        angle = self.rng.uniform(0, 2*np.pi)
        vx = speed * np.cos(angle)
        vy = speed * np.sin(angle)
        
        # Generate positions
        t = np.arange(num_timesteps) * self.dt
        x = start_x + vx * t
        y = start_y + vy * t
        
        trajectory = np.stack([x, y], axis=-1)
        return trajectory
    
    def _circular_trajectory(self, num_timesteps, speed_range):
        """Generate circular (turning) trajectory."""
        # Random starting position
        center_x = self.rng.uniform(-self.scene_size/4, self.scene_size/4)
        center_y = self.rng.uniform(-self.scene_size/4, self.scene_size/4)
        
        # Random radius and angular velocity
        radius = self.rng.uniform(5.0, 15.0)
        speed = self.rng.uniform(*speed_range)
        angular_velocity = speed / radius
        
        # Random starting angle
        start_angle = self.rng.uniform(0, 2*np.pi)
        
        # Generate positions
        t = np.arange(num_timesteps) * self.dt
        angles = start_angle + angular_velocity * t
        x = center_x + radius * np.cos(angles)
        y = center_y + radius * np.sin(angles)
        
        trajectory = np.stack([x, y], axis=-1)
        return trajectory
    
    def _stop_go_trajectory(self, num_timesteps, speed_range):
        """Generate stop-and-go trajectory."""
        # Random starting position
        start_x = self.rng.uniform(-self.scene_size/2, self.scene_size/2)
        start_y = self.rng.uniform(-self.scene_size/2, self.scene_size/2)
        
        # Random direction
        angle = self.rng.uniform(0, 2*np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        
        # Generate speed profile with stops
        speeds = np.zeros(num_timesteps)
        is_moving = True
        segment_length = self.rng.randint(5, 15)
        current_segment = 0
        
        for t in range(num_timesteps):
            if current_segment >= segment_length:
                is_moving = not is_moving
                segment_length = self.rng.randint(5, 15)
                current_segment = 0
            
            if is_moving:
                speeds[t] = self.rng.uniform(*speed_range)
            else:
                speeds[t] = 0.0
            
            current_segment += 1
        
        # Integrate to get positions
        positions = [np.array([start_x, start_y])]
        for t in range(1, num_timesteps):
            pos = positions[-1] + direction * speeds[t] * self.dt
            positions.append(pos)
        
        trajectory = np.array(positions)
        return trajectory
    
    def _interactive_trajectory(self, num_timesteps, speed_range):
        """Generate trajectory with potential interactions."""
        # Start with linear trajectory
        trajectory = self._linear_trajectory(num_timesteps, speed_range)
        
        # Add some noise for more realistic motion
        noise_scale = 0.5
        noise = self.rng.randn(num_timesteps, 2) * noise_scale
        trajectory += noise
        
        # Smooth the noisy trajectory
        window = 3
        for i in range(window, num_timesteps):
            trajectory[i] = np.mean(trajectory[i-window:i+1], axis=0)
        
        return trajectory
    
    def generate_dataset(self, num_scenarios, num_agents_range, history_length, future_length):
        """
        Generate a complete dataset with multiple scenarios.
        
        Args:
            num_scenarios: Number of scenarios to generate
            num_agents_range: Tuple (min_agents, max_agents)
            history_length: Number of historical timesteps
            future_length: Number of future timesteps
            
        Returns:
            scenarios: List of scenario dictionaries
        """
        scenarios = []
        total_timesteps = history_length + future_length
        
        for i in range(num_scenarios):
            num_agents = self.rng.randint(*num_agents_range)
            scenario = self.generate_scenario(num_agents, total_timesteps, history_length)
            scenario['scenario_id'] = f'scenario_{i:05d}'
            scenarios.append(scenario)
        
        return scenarios
    
    def save_dataset(self, scenarios, filepath):
        """Save generated dataset to file."""
        np.save(filepath, scenarios, allow_pickle=True)
    
    def load_dataset(self, filepath):
        """Load dataset from file."""
        return np.load(filepath, allow_pickle=True)
