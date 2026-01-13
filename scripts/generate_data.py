"""
Script to generate synthetic trajectory dataset.
"""

import os
import sys
import yaml
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataloaders.synthetic_generator import SyntheticTrajectoryGenerator


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic trajectory dataset')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output_dir', type=str, default='data/processed',
                       help='Output directory for generated data')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    data_config = config['data']
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize generator
    generator = SyntheticTrajectoryGenerator(
        dt=data_config['dt'],
        scene_size=data_config['scene_size'],
        agent_types=data_config['agent_types']
    )
    
    print("Generating synthetic trajectory dataset...")
    print(f"Configuration:")
    print(f"  - Train scenarios: {data_config['num_train_scenarios']}")
    print(f"  - Val scenarios: {data_config['num_val_scenarios']}")
    print(f"  - Test scenarios: {data_config['num_test_scenarios']}")
    print(f"  - History length: {data_config['history_length']}")
    print(f"  - Future length: {data_config['future_length']}")
    print(f"  - Agents per scenario: {data_config['num_agents_range']}")
    
    # Generate training data
    print("\nGenerating training data...")
    generator.set_seed(args.seed)
    train_scenarios = generator.generate_dataset(
        num_scenarios=data_config['num_train_scenarios'],
        num_agents_range=tuple(data_config['num_agents_range']),
        history_length=data_config['history_length'],
        future_length=data_config['future_length']
    )
    train_path = os.path.join(args.output_dir, 'train_scenarios.npy')
    generator.save_dataset(train_scenarios, train_path)
    print(f"Saved training data to {train_path}")
    
    # Generate validation data
    print("\nGenerating validation data...")
    generator.set_seed(args.seed + 1)
    val_scenarios = generator.generate_dataset(
        num_scenarios=data_config['num_val_scenarios'],
        num_agents_range=tuple(data_config['num_agents_range']),
        history_length=data_config['history_length'],
        future_length=data_config['future_length']
    )
    val_path = os.path.join(args.output_dir, 'val_scenarios.npy')
    generator.save_dataset(val_scenarios, val_path)
    print(f"Saved validation data to {val_path}")
    
    # Generate test data
    print("\nGenerating test data...")
    generator.set_seed(args.seed + 2)
    test_scenarios = generator.generate_dataset(
        num_scenarios=data_config['num_test_scenarios'],
        num_agents_range=tuple(data_config['num_agents_range']),
        history_length=data_config['history_length'],
        future_length=data_config['future_length']
    )
    test_path = os.path.join(args.output_dir, 'test_scenarios.npy')
    generator.save_dataset(test_scenarios, test_path)
    print(f"Saved test data to {test_path}")
    
    print("\n✓ Dataset generation completed successfully!")
    print(f"Total scenarios generated: {len(train_scenarios) + len(val_scenarios) + len(test_scenarios)}")


if __name__ == '__main__':
    main()
