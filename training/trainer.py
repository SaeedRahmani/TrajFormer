"""
Training loop and trainer class.

Handles model training, validation, and checkpointing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import time
from tqdm import tqdm
import numpy as np
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.losses import MultiModalLoss
from evaluation.metrics import compute_min_ade, compute_min_fde, compute_miss_rate


class Trainer:
    """
    Trainer class for trajectory prediction models.
    
    Args:
        model: Trajectory prediction model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration dictionary
        device: Device to train on ('cuda' or 'cpu')
        log_dir: Directory for tensorboard logs
        checkpoint_dir: Directory for model checkpoints
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config,
        device='cuda',
        log_dir='./logs',
        checkpoint_dir='./checkpoints'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Loss function
        self.criterion = MultiModalLoss(
            loss_type='nll',
            regression_weight=1.0,
            confidence_weight=0.1
        )
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        if config['scheduler'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config['num_epochs']
            )
        elif config['scheduler'] == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=10
            )
        
        # Tensorboard writer
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        
        # Checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.checkpoint_dir = checkpoint_dir
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_ade = float('inf')
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        epoch_metrics = {
            'trajectory_loss': 0.0,
            'confidence_reg': 0.0,
        }
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            outputs = self.model(batch)
            predictions = outputs['trajectories']
            confidences = outputs['confidences']
            targets = batch['future']
            mask = batch.get('future_mask', None)
            
            # Compute loss
            loss, loss_dict = self.criterion(predictions, targets, confidences, mask)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.config.get('grad_clip', None):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            
            self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            for key, value in loss_dict.items():
                if key in epoch_metrics:
                    epoch_metrics[key] += value
            
            # Update progress bar
            if batch_idx % self.config.get('log_interval', 10) == 0:
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
                })
        
        # Average metrics
        num_batches = len(self.train_loader)
        epoch_loss /= num_batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        return epoch_loss, epoch_metrics
    
    def validate(self):
        """Validate the model."""
        self.model.eval()
        val_loss = 0.0
        
        # Metrics
        all_ades = []
        all_fdes = []
        all_miss_rates = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                # Move data to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(batch)
                predictions = outputs['trajectories']
                confidences = outputs['confidences']
                targets = batch['future']
                mask = batch.get('future_mask', None)
                
                # Compute loss
                loss, _ = self.criterion(predictions, targets, confidences, mask)
                val_loss += loss.item()
                
                # Compute metrics
                ade = compute_min_ade(predictions, targets, mask)
                fde = compute_min_fde(predictions, targets, mask)
                miss_rate = compute_miss_rate(predictions, targets, threshold=2.0, mask=mask)
                
                all_ades.append(ade)
                all_fdes.append(fde)
                all_miss_rates.append(miss_rate)
        
        # Average metrics
        val_loss /= len(self.val_loader)
        avg_ade = np.mean(all_ades)
        avg_fde = np.mean(all_fdes)
        avg_miss_rate = np.mean(all_miss_rates)
        
        metrics = {
            'val_loss': val_loss,
            'val_ade': avg_ade,
            'val_fde': avg_fde,
            'val_miss_rate': avg_miss_rate,
        }
        
        return metrics
    
    def train(self, num_epochs=None):
        """
        Train the model for specified number of epochs.
        
        Args:
            num_epochs: Number of epochs (if None, uses config)
        """
        if num_epochs is None:
            num_epochs = self.config['num_epochs']
        
        print(f"Starting training for {num_epochs} epochs")
        print(f"Model has {self.model.count_parameters():,} parameters")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_metrics = self.train_epoch()
            
            # Log training metrics
            self.writer.add_scalar('train/loss', train_loss, epoch)
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'train/{key}', value, epoch)
            self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], epoch)
            
            print(f"\nEpoch {epoch}: train_loss={train_loss:.4f}")
            
            # Validate
            if (epoch + 1) % self.config.get('val_interval', 5) == 0:
                val_metrics = self.validate()
                
                # Log validation metrics
                for key, value in val_metrics.items():
                    self.writer.add_scalar(f'val/{key}', value, epoch)
                
                print(f"Validation: loss={val_metrics['val_loss']:.4f}, "
                      f"ADE={val_metrics['val_ade']:.4f}, "
                      f"FDE={val_metrics['val_fde']:.4f}, "
                      f"MR={val_metrics['val_miss_rate']:.4f}")
                
                # Save best model
                if val_metrics['val_ade'] < self.best_val_ade:
                    self.best_val_ade = val_metrics['val_ade']
                    self.best_val_loss = val_metrics['val_loss']
                    self.save_checkpoint('best_model.pt', val_metrics)
                    print(f"Saved best model (ADE={self.best_val_ade:.4f})")
                
                # Update scheduler
                if self.config['scheduler'] == 'plateau':
                    self.scheduler.step(val_metrics['val_loss'])
            
            # Update scheduler (for non-plateau schedulers)
            if self.config['scheduler'] != 'plateau':
                self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config.get('save_interval', 10) == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt')
        
        print("\nTraining completed!")
        print(f"Best validation ADE: {self.best_val_ade:.4f}")
        
        self.writer.close()
    
    def save_checkpoint(self, filename, metrics=None):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_ade': self.best_val_ade,
        }
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        filepath = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filepath):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_ade = checkpoint['best_val_ade']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
