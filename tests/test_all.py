"""
Unit tests for trajectory prediction components.
"""

import os
import sys
import unittest
import torch
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TrajectoryTransformer
from data.dataloaders.synthetic_generator import SyntheticTrajectoryGenerator
from data.dataloaders.trajectory_dataset import TrajectoryDataset
from data.dataloaders.preprocessing import collate_fn
from training.losses import nll_loss, MultiModalLoss
from evaluation.metrics import compute_min_ade, compute_min_fde, compute_miss_rate
from utils.transforms import rotate_trajectory, agent_centric_transform
from torch.utils.data import DataLoader


class TestSyntheticDataGenerator(unittest.TestCase):
    """Test synthetic data generation."""
    
    def setUp(self):
        self.generator = SyntheticTrajectoryGenerator(dt=0.5, scene_size=50.0)
        self.generator.set_seed(42)
    
    def test_scenario_generation(self):
        """Test generating a single scenario."""
        scenario = self.generator.generate_scenario(
            num_agents=5,
            total_timesteps=16,
            history_length=4
        )
        
        self.assertIn('trajectories', scenario)
        self.assertIn('agent_types', scenario)
        self.assertEqual(scenario['trajectories'].shape, (5, 16, 2))
        self.assertEqual(len(scenario['agent_types']), 5)
    
    def test_dataset_generation(self):
        """Test generating multiple scenarios."""
        scenarios = self.generator.generate_dataset(
            num_scenarios=10,
            num_agents_range=(3, 8),
            history_length=4,
            future_length=12
        )
        
        self.assertEqual(len(scenarios), 10)
        for scenario in scenarios:
            self.assertIn('scenario_id', scenario)
            num_agents = scenario['trajectories'].shape[0]
            self.assertGreaterEqual(num_agents, 3)
            self.assertLessEqual(num_agents, 8)


class TestDataset(unittest.TestCase):
    """Test trajectory dataset."""
    
    def setUp(self):
        generator = SyntheticTrajectoryGenerator(dt=0.5, scene_size=50.0)
        generator.set_seed(42)
        self.scenarios = generator.generate_dataset(
            num_scenarios=20,
            num_agents_range=(3, 8),
            history_length=4,
            future_length=12
        )
        self.dataset = TrajectoryDataset(
            self.scenarios,
            history_length=4,
            future_length=12,
            dt=0.5
        )
    
    def test_dataset_length(self):
        """Test dataset length."""
        self.assertEqual(len(self.dataset), 20)
    
    def test_sample_format(self):
        """Test sample data format."""
        sample = self.dataset[0]
        
        self.assertIn('history', sample)
        self.assertIn('future', sample)
        self.assertIn('history_mask', sample)
        self.assertIn('agent_type', sample)
        
        # Check shapes
        num_agents = sample['history'].shape[0]
        self.assertEqual(sample['history'].shape[1], 4)
        self.assertEqual(sample['history'].shape[2], 7)  # 7 features
        self.assertEqual(sample['future'].shape, (num_agents, 12, 2))
    
    def test_dataloader(self):
        """Test data loader batching."""
        loader = DataLoader(self.dataset, batch_size=4, collate_fn=collate_fn)
        batch = next(iter(loader))
        
        self.assertEqual(batch['history'].shape[0], 4)
        self.assertIn('agent_mask', batch)


class TestModel(unittest.TestCase):
    """Test trajectory transformer model."""
    
    def setUp(self):
        self.model = TrajectoryTransformer(
            d_model=128,
            n_heads=4,
            n_encoder_layers=2,
            n_decoder_layers=2,
            n_modes=3,
            history_length=4,
            future_length=12,
            dropout=0.1
        )
        
        # Create dummy batch
        self.batch = {
            'history': torch.randn(2, 5, 4, 7),
            'history_mask': torch.ones(2, 5, 4),
            'agent_mask': torch.ones(2, 5),
        }
    
    def test_forward_pass(self):
        """Test model forward pass."""
        outputs = self.model(self.batch)
        
        self.assertIn('trajectories', outputs)
        self.assertIn('confidences', outputs)
        
        # Check shapes
        batch_size, num_agents = 2, 5
        self.assertEqual(outputs['trajectories'].shape, (batch_size, num_agents, 3, 12, 2))
        self.assertEqual(outputs['confidences'].shape, (batch_size, num_agents, 3))
    
    def test_confidence_sum(self):
        """Test that confidences sum to 1."""
        outputs = self.model(self.batch)
        confidence_sums = outputs['confidences'].sum(dim=-1)
        
        torch.testing.assert_close(
            confidence_sums,
            torch.ones_like(confidence_sums),
            rtol=1e-5,
            atol=1e-5
        )
    
    def test_parameter_count(self):
        """Test parameter counting."""
        param_count = self.model.count_parameters()
        self.assertGreater(param_count, 0)


class TestLoss(unittest.TestCase):
    """Test loss functions."""
    
    def setUp(self):
        self.predictions = torch.randn(2, 5, 3, 12, 2)
        self.targets = torch.randn(2, 5, 12, 2)
        self.confidences = torch.softmax(torch.randn(2, 5, 3), dim=-1)
    
    def test_nll_loss(self):
        """Test NLL loss computation."""
        loss = nll_loss(self.predictions, self.targets, self.confidences)
        
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)
    
    def test_multimodal_loss(self):
        """Test multi-modal loss."""
        criterion = MultiModalLoss(loss_type='nll')
        loss, loss_dict = criterion(self.predictions, self.targets, self.confidences)
        
        self.assertIn('total_loss', loss_dict)
        self.assertIn('trajectory_loss', loss_dict)
        self.assertGreater(loss.item(), 0)


class TestMetrics(unittest.TestCase):
    """Test evaluation metrics."""
    
    def setUp(self):
        self.predictions = torch.randn(2, 5, 3, 12, 2)
        self.targets = torch.randn(2, 5, 12, 2)
    
    def test_min_ade(self):
        """Test minADE computation."""
        ade = compute_min_ade(self.predictions, self.targets)
        
        self.assertIsInstance(ade, float)
        self.assertGreater(ade, 0)
    
    def test_min_fde(self):
        """Test minFDE computation."""
        fde = compute_min_fde(self.predictions, self.targets)
        
        self.assertIsInstance(fde, float)
        self.assertGreater(fde, 0)
    
    def test_miss_rate(self):
        """Test miss rate computation."""
        mr = compute_miss_rate(self.predictions, self.targets, threshold=2.0)
        
        self.assertIsInstance(mr, float)
        self.assertGreaterEqual(mr, 0.0)
        self.assertLessEqual(mr, 1.0)


class TestTransforms(unittest.TestCase):
    """Test coordinate transformations."""
    
    def test_rotation(self):
        """Test trajectory rotation."""
        trajectory = np.array([[1.0, 0.0], [2.0, 0.0]])
        angle = np.pi / 2  # 90 degrees
        
        rotated = rotate_trajectory(trajectory, angle)
        
        # After 90 degree rotation, (1, 0) becomes (0, 1)
        np.testing.assert_allclose(rotated[0], [0.0, 1.0], atol=1e-6)
    
    def test_agent_centric_transform(self):
        """Test agent-centric transformation."""
        trajectory = np.array([[5.0, 5.0], [6.0, 5.0]])
        ref_pos = np.array([5.0, 5.0])
        ref_heading = 0.0
        
        transformed = agent_centric_transform(trajectory, ref_pos, ref_heading)
        
        # First point should be at origin
        np.testing.assert_allclose(transformed[0], [0.0, 0.0], atol=1e-6)


class TestGradients(unittest.TestCase):
    """Test gradient flow."""
    
    def test_gradient_flow(self):
        """Test that gradients flow through the model."""
        model = TrajectoryTransformer(
            d_model=64,
            n_heads=2,
            n_encoder_layers=1,
            n_decoder_layers=1,
            n_modes=2,
            history_length=4,
            future_length=12,
        )
        
        batch = {
            'history': torch.randn(1, 3, 4, 7),
            'history_mask': torch.ones(1, 3, 4),
            'agent_mask': torch.ones(1, 3),
        }
        
        outputs = model(batch)
        targets = torch.randn(1, 3, 12, 2)
        
        loss = nll_loss(outputs['trajectories'], targets, outputs['confidences'])
        loss.backward()
        
        # Check that gradients exist
        has_grad = False
        for param in model.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        
        self.assertTrue(has_grad, "No gradients found in model parameters")


def run_tests():
    """Run all tests."""
    print("\n" + "="*70)
    print(" "*25 + "RUNNING UNIT TESTS")
    print("="*70 + "\n")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestSyntheticDataGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestDataset))
    suite.addTests(loader.loadTestsFromTestCase(TestModel))
    suite.addTests(loader.loadTestsFromTestCase(TestLoss))
    suite.addTests(loader.loadTestsFromTestCase(TestMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestTransforms))
    suite.addTests(loader.loadTestsFromTestCase(TestGradients))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*70)
    if result.wasSuccessful():
        print(" "*20 + "ALL TESTS PASSED! ✓")
    else:
        print(" "*20 + "SOME TESTS FAILED! ✗")
    print("="*70 + "\n")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
