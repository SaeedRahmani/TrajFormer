"""
Evaluation script for trajectory prediction model.
"""

import os
import sys
import yaml
import argparse
import torch
from torch.utils.data import DataLoader

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TrajectoryTransformer
from data.dataloaders.trajectory_dataset import TrajectoryDatasetFromFile
from data.dataloaders.preprocessing import collate_fn
from evaluation import Evaluator
from evaluation.visualization import visualize_scenario_batch
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description='Evaluate trajectory prediction model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    parser.add_argument('--per_type', action='store_true',
                       help='Evaluate per agent type')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logger
    logger = setup_logger('eval', config['paths']['log_dir'])
    logger.info("Starting evaluation script")
    
    # Device
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load test dataset
    logger.info("Loading test dataset...")
    test_dataset = TrajectoryDatasetFromFile(
        filepath=os.path.join(config['paths']['data_dir'], 'test_scenarios.npy'),
        history_length=config['data']['history_length'],
        future_length=config['data']['future_length'],
        dt=config['data']['dt']
    )
    logger.info(f"Test dataset: {len(test_dataset)} scenarios")
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        collate_fn=collate_fn,
        pin_memory=True if device == 'cuda' else False
    )
    
    # Create model
    logger.info("Creating model...")
    model = TrajectoryTransformer(
        d_model=config['model']['d_model'],
        n_heads=config['model']['n_heads'],
        n_encoder_layers=config['model']['n_encoder_layers'],
        n_decoder_layers=config['model']['n_decoder_layers'],
        n_modes=config['model']['n_modes'],
        history_length=config['data']['history_length'],
        future_length=config['data']['future_length'],
        dropout=config['model']['dropout'],
        input_dim=7,
        output_dim=2,
        max_agents=config['model']['max_agents']
    )
    
    # Load checkpoint
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Loaded model from epoch {checkpoint['epoch']}")
    
    # Create evaluator
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        results_dir=config['paths']['results_dir']
    )
    
    # Evaluate
    logger.info("Evaluating model...")
    results = evaluator.evaluate(save_predictions=args.visualize)
    
    # Evaluate per agent type if requested
    if args.per_type:
        logger.info("Evaluating per agent type...")
        per_type_results = evaluator.evaluate_per_agent_type()
    
    # Visualize if requested
    if args.visualize:
        logger.info("Generating visualizations...")
        vis_dir = os.path.join(config['paths']['results_dir'], 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        
        # Visualize first batch
        batch = next(iter(test_loader))
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                for k, v in batch.items()}
        
        model.eval()
        with torch.no_grad():
            predictions = model(batch)
        
        visualize_scenario_batch(batch, predictions, 
                               num_scenarios=config['evaluation']['visualize_samples'],
                               save_dir=vis_dir)
        logger.info(f"Visualizations saved to {vis_dir}")
    
    logger.info("Evaluation completed!")


if __name__ == '__main__':
    main()
