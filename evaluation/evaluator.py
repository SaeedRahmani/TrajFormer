"""
Evaluator class for trajectory prediction models.

Handles comprehensive evaluation on test sets.
"""

import torch
import numpy as np
from tqdm import tqdm
import json
import os

from .metrics import compute_all_metrics


class Evaluator:
    """
    Evaluator for trajectory prediction models.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to evaluate on
        results_dir: Directory to save results
    """
    
    def __init__(self, model, test_loader, device='cuda', results_dir='./results'):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.results_dir = results_dir
        
        os.makedirs(results_dir, exist_ok=True)
    
    def evaluate(self, save_predictions=False):
        """
        Evaluate model on test set.
        
        Args:
            save_predictions: Whether to save predictions for visualization
            
        Returns:
            results: Dictionary of evaluation results
        """
        self.model.eval()
        
        all_metrics = {
            'minADE': [],
            'minFDE': [],
            'ADE': [],
            'FDE': [],
            'MissRate@2m': [],
            'diversity': [],
        }
        
        all_predictions = []
        all_targets = []
        all_scenario_ids = []
        
        print("Evaluating model...")
        with torch.no_grad():
            for batch in tqdm(self.test_loader):
                # Move data to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(batch)
                predictions = outputs['trajectories']
                confidences = outputs['confidences']
                targets = batch['future']
                mask = batch.get('future_mask', None)
                
                # Compute metrics
                metrics = compute_all_metrics(predictions, targets, confidences, mask)
                
                # Accumulate metrics
                for key, value in metrics.items():
                    all_metrics[key].append(value)
                
                # Save predictions if requested
                if save_predictions:
                    all_predictions.append(predictions.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())
                    all_scenario_ids.extend(batch['scenario_id'])
        
        # Average metrics
        results = {key: np.mean(values) for key, values in all_metrics.items()}
        results['std_minADE'] = np.std(all_metrics['minADE'])
        results['std_minFDE'] = np.std(all_metrics['minFDE'])
        
        # Print results
        print("\n" + "="*50)
        print("Evaluation Results:")
        print("="*50)
        for key, value in results.items():
            print(f"{key:20s}: {value:.4f}")
        print("="*50 + "\n")
        
        # Save results
        self.save_results(results)
        
        # Save predictions if requested
        if save_predictions:
            self.save_predictions(all_predictions, all_targets, all_scenario_ids)
        
        return results
    
    def evaluate_per_agent_type(self):
        """
        Evaluate model separately for each agent type.
        
        Returns:
            results_per_type: Dictionary of results per agent type
        """
        self.model.eval()
        
        agent_type_names = ['vehicle', 'pedestrian', 'cyclist']
        results_per_type = {name: {
            'minADE': [],
            'minFDE': [],
            'MissRate@2m': [],
        } for name in agent_type_names}
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Evaluating per agent type"):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                outputs = self.model(batch)
                predictions = outputs['trajectories']
                targets = batch['future']
                agent_types = batch['agent_type']
                mask = batch.get('future_mask', None)
                
                # Process each agent type separately
                for agent_type_idx, agent_type_name in enumerate(agent_type_names):
                    # Filter agents of this type
                    type_mask = (agent_types == agent_type_idx)
                    
                    if type_mask.any():
                        # Get predictions and targets for this type
                        type_pred = predictions[type_mask]
                        type_target = targets[type_mask]
                        type_future_mask = mask[type_mask] if mask is not None else None
                        
                        # Compute metrics
                        metrics = compute_all_metrics(
                            type_pred.unsqueeze(0), 
                            type_target.unsqueeze(0),
                            mask=type_future_mask.unsqueeze(0) if type_future_mask is not None else None
                        )
                        
                        results_per_type[agent_type_name]['minADE'].append(metrics['minADE'])
                        results_per_type[agent_type_name]['minFDE'].append(metrics['minFDE'])
                        results_per_type[agent_type_name]['MissRate@2m'].append(metrics['MissRate@2m'])
        
        # Average metrics
        final_results = {}
        for agent_type_name in agent_type_names:
            final_results[agent_type_name] = {
                key: np.mean(values) if len(values) > 0 else 0.0
                for key, values in results_per_type[agent_type_name].items()
            }
        
        # Print results
        print("\n" + "="*50)
        print("Results per Agent Type:")
        print("="*50)
        for agent_type_name, metrics in final_results.items():
            print(f"\n{agent_type_name.upper()}:")
            for key, value in metrics.items():
                print(f"  {key:20s}: {value:.4f}")
        print("="*50 + "\n")
        
        return final_results
    
    def save_results(self, results):
        """Save evaluation results to JSON file."""
        filepath = os.path.join(self.results_dir, 'evaluation_results.json')
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {filepath}")
    
    def save_predictions(self, predictions, targets, scenario_ids):
        """Save predictions for later visualization."""
        filepath = os.path.join(self.results_dir, 'predictions.npz')
        np.savez(
            filepath,
            predictions=np.concatenate(predictions, axis=0),
            targets=np.concatenate(targets, axis=0),
            scenario_ids=scenario_ids
        )
        print(f"Predictions saved to {filepath}")
