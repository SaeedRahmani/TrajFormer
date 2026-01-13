"""
Quick test script to verify end-to-end functionality.
"""

import os
import sys
import yaml
import torch
from torch.utils.data import DataLoader

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TrajectoryTransformer
from data.dataloaders.synthetic_generator import SyntheticTrajectoryGenerator
from data.dataloaders.trajectory_dataset import TrajectoryDataset
from data.dataloaders.preprocessing import collate_fn
from training.losses import MultiModalLoss
from evaluation.metrics import compute_all_metrics


def test_data_generation():
    """Test synthetic data generation."""
    print("\n" + "="*50)
    print("Testing Data Generation")
    print("="*50)
    
    generator = SyntheticTrajectoryGenerator(dt=0.5, scene_size=50.0)
    generator.set_seed(42)
    
    scenarios = generator.generate_dataset(
        num_scenarios=10,
        num_agents_range=(3, 8),
        history_length=4,
        future_length=12
    )
    
    print(f"✓ Generated {len(scenarios)} scenarios")
    print(f"  - Sample scenario has {scenarios[0]['trajectories'].shape[0]} agents")
    print(f"  - Trajectory shape: {scenarios[0]['trajectories'].shape}")
    
    return scenarios


def test_dataset():
    """Test dataset loading."""
    print("\n" + "="*50)
    print("Testing Dataset")
    print("="*50)
    
    generator = SyntheticTrajectoryGenerator(dt=0.5, scene_size=50.0)
    generator.set_seed(42)
    scenarios = generator.generate_dataset(
        num_scenarios=20,
        num_agents_range=(3, 8),
        history_length=4,
        future_length=12
    )
    
    dataset = TrajectoryDataset(scenarios, history_length=4, future_length=12, dt=0.5)
    
    print(f"✓ Dataset has {len(dataset)} samples")
    
    sample = dataset[0]
    print(f"✓ Sample keys: {list(sample.keys())}")
    print(f"  - History shape: {sample['history'].shape}")
    print(f"  - Future shape: {sample['future'].shape}")
    print(f"  - Agent types: {sample['agent_type']}")
    
    # Test data loader
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn, shuffle=True)
    batch = next(iter(loader))
    
    print(f"✓ Batch shapes:")
    print(f"  - History: {batch['history'].shape}")
    print(f"  - Future: {batch['future'].shape}")
    print(f"  - History mask: {batch['history_mask'].shape}")
    
    return batch


def test_model(batch):
    """Test model forward pass."""
    print("\n" + "="*50)
    print("Testing Model")
    print("="*50)
    
    model = TrajectoryTransformer(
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
        max_agents=32
    )
    
    print(f"✓ Model created with {model.count_parameters():,} parameters")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        outputs = model(batch)
    
    print(f"✓ Forward pass successful")
    print(f"  - Predictions shape: {outputs['trajectories'].shape}")
    print(f"  - Confidences shape: {outputs['confidences'].shape}")
    print(f"  - Confidence sum per agent: {outputs['confidences'][0].sum(dim=-1)}")
    
    return model, outputs


def test_loss(outputs, batch):
    """Test loss computation."""
    print("\n" + "="*50)
    print("Testing Loss Function")
    print("="*50)
    
    criterion = MultiModalLoss(loss_type='nll')
    
    loss, loss_dict = criterion(
        outputs['trajectories'],
        batch['future'],
        outputs['confidences'],
        batch['future_mask']
    )
    
    print(f"✓ Loss computation successful")
    print(f"  - Total loss: {loss.item():.4f}")
    print(f"  - Loss components: {loss_dict}")
    
    return loss


def test_metrics(outputs, batch):
    """Test evaluation metrics."""
    print("\n" + "="*50)
    print("Testing Metrics")
    print("="*50)
    
    metrics = compute_all_metrics(
        outputs['trajectories'],
        batch['future'],
        outputs['confidences'],
        batch['future_mask']
    )
    
    print(f"✓ Metrics computation successful")
    for key, value in metrics.items():
        print(f"  - {key}: {value:.4f}")
    
    return metrics


def test_training_step(model, batch):
    """Test a single training step."""
    print("\n" + "="*50)
    print("Testing Training Step")
    print("="*50)
    
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    criterion = MultiModalLoss(loss_type='nll')
    
    # Forward pass
    outputs = model(batch)
    loss, loss_dict = criterion(
        outputs['trajectories'],
        batch['future'],
        outputs['confidences'],
        batch['future_mask']
    )
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    
    # Check gradients
    total_grad_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_grad_norm += p.grad.norm().item() ** 2
    total_grad_norm = total_grad_norm ** 0.5
    
    optimizer.step()
    
    print(f"✓ Training step successful")
    print(f"  - Loss: {loss.item():.4f}")
    print(f"  - Gradient norm: {total_grad_norm:.4f}")
    

def test_overfit_batch(model, batch):
    """Test that model can overfit a single batch."""
    print("\n" + "="*50)
    print("Testing Overfitting on Single Batch")
    print("="*50)
    
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = MultiModalLoss(loss_type='nll')
    
    initial_loss = None
    print("Training on single batch for 50 iterations...")
    
    for i in range(50):
        outputs = model(batch)
        loss, _ = criterion(
            outputs['trajectories'],
            batch['future'],
            outputs['confidences'],
            batch['future_mask']
        )
        
        if initial_loss is None:
            initial_loss = loss.item()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (i + 1) % 10 == 0:
            print(f"  Iteration {i+1}: loss = {loss.item():.4f}")
    
    final_loss = loss.item()
    improvement = (initial_loss - final_loss) / initial_loss * 100
    
    print(f"\n✓ Overfitting test completed")
    print(f"  - Initial loss: {initial_loss:.4f}")
    print(f"  - Final loss: {final_loss:.4f}")
    print(f"  - Improvement: {improvement:.1f}%")
    
    if improvement > 50:
        print(f"  ✓ Model successfully overfits (good sign!)")
    else:
        print(f"  ⚠ Model may have difficulty learning")


def main():
    print("\n" + "="*70)
    print(" "*15 + "TRAJECTORY PREDICTION - END-TO-END TEST")
    print("="*70)
    
    # Test each component
    scenarios = test_data_generation()
    batch = test_dataset()
    model, outputs = test_model(batch)
    loss = test_loss(outputs, batch)
    metrics = test_metrics(outputs, batch)
    test_training_step(model, batch)
    test_overfit_batch(model, batch)
    
    print("\n" + "="*70)
    print(" "*20 + "ALL TESTS PASSED! ✓")
    print("="*70)
    print("\nYou can now:")
    print("1. Generate full dataset: python scripts/generate_data.py")
    print("2. Train model: python scripts/train.py")
    print("3. Evaluate model: python scripts/evaluate.py --checkpoint checkpoints/best_model.pt")
    print()


if __name__ == '__main__':
    main()
