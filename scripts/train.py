"""
Training script for trajectory prediction model.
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
from training import Trainer
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description='Train trajectory prediction model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logger
    logger = setup_logger('train', config['paths']['log_dir'])
    logger.info("Starting training script")
    
    # Set random seed
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['seed'])
    
    # Device
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load datasets
    logger.info("Loading datasets...")
    train_dataset = TrajectoryDatasetFromFile(
        filepath=os.path.join(config['paths']['data_dir'], 'train_scenarios.npy'),
        history_length=config['data']['history_length'],
        future_length=config['data']['future_length'],
        dt=config['data']['dt']
    )
    
    val_dataset = TrajectoryDatasetFromFile(
        filepath=os.path.join(config['paths']['data_dir'], 'val_scenarios.npy'),
        history_length=config['data']['history_length'],
        future_length=config['data']['future_length'],
        dt=config['data']['dt']
    )
    
    logger.info(f"Train dataset: {len(train_dataset)} scenarios")
    logger.info(f"Val dataset: {len(val_dataset)} scenarios")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        collate_fn=collate_fn,
        pin_memory=True if device == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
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
        input_dim=7,  # [x, y, vx, vy, heading, agent_type, valid]
        output_dim=2,  # [x, y]
        max_agents=config['model']['max_agents']
    )
    
    logger.info(f"Model has {model.count_parameters():,} parameters")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        device=device,
        log_dir=config['paths']['log_dir'],
        checkpoint_dir=config['paths']['checkpoint_dir']
    )
    
    # Resume from checkpoint if provided
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train
    logger.info("Starting training...")
    trainer.train(num_epochs=config['training']['num_epochs'])
    
    logger.info("Training completed!")


if __name__ == '__main__':
    main()
