# TrajFormer: Transformer-Based Multi-Agent Trajectory Prediction

A state-of-the-art trajectory prediction system using transformer architecture for multi-agent motion forecasting.

## Features

- **Motion Transformer Architecture**: Query-based multi-modal decoder with 7.9M parameters
- **Multi-Modal Predictions**: Generates K=6 diverse future trajectories per agent
- **Attention Mechanisms**: Self-attention for temporal encoding and cross-attention for social interactions
- **Comprehensive Metrics**: minADE, minFDE, Miss Rate, and diversity score
- **Flexible Data Pipeline**: Synthetic trajectory generator with realistic motion patterns

## Architecture

TrajFormer implements a modern transformer-based approach inspired by state-of-the-art methods (MTR, Wayformer, AgentFormer):

- **Trajectory Encoder**: Processes historical agent trajectories with positional encoding
- **Social Encoder**: Captures agent-agent interactions through attention mechanisms
- **Multi-Modal Decoder**: Query-based decoder with learnable mode embeddings
- **Loss Function**: Negative Log-Likelihood (NLL) for probabilistic multi-modal prediction

## Installation

```bash
# Clone repository
git clone https://github.com/SaeedRahmani/TrajFormer.git
cd TrajFormer

# Install dependencies
pip install torch numpy matplotlib tqdm pyyaml tensorboard
```

## Quick Start

### 1. Generate Synthetic Data

```bash
python scripts/generate_data.py
```

This creates 1400 scenarios (1000 train, 200 val, 200 test) with realistic motion patterns.

### 2. Train Model

```bash
# Quick test (smaller model, faster training)
python scripts/train.py --config configs/quick_test.yaml

# Full model
python scripts/train.py --config configs/default.yaml
```

### 3. Evaluate

```bash
python scripts/evaluate.py --checkpoint checkpoints/quick_test/best_model.pth --visualize
```

## Project Structure

```
TrajFormer/
├── configs/              # Configuration files
│   ├── default.yaml     # Full model configuration
│   └── quick_test.yaml  # Quick test configuration
├── models/              # Model architectures
│   ├── attention.py     # Attention mechanisms
│   ├── encoders.py      # Trajectory and social encoders
│   ├── decoders.py      # Multi-modal decoder
│   └── transformer_model.py  # Main TrajFormer model
├── data/                # Data pipeline
│   └── dataloaders/
│       ├── synthetic_generator.py  # Synthetic data generation
│       └── trajectory_dataset.py   # Dataset class
├── training/            # Training utilities
│   ├── trainer.py       # Training loop
│   └── losses.py        # Loss functions
├── evaluation/          # Evaluation metrics
│   ├── metrics.py       # Trajectory prediction metrics
│   └── visualize.py     # Visualization tools
├── utils/               # Utility functions
│   └── transforms.py    # Data transformations
└── scripts/             # Executable scripts
    ├── train.py
    ├── evaluate.py
    └── generate_data.py
```

## Model Performance

Results on synthetic dataset (10 epochs, quick test config):

| Metric | Value |
|--------|-------|
| minADE | 5.09 m |
| minFDE | 12.22 m |
| Miss Rate@2m | 91.6% |
| Training Loss | 34.03 |

## Configuration

TrajFormer supports flexible configuration through YAML files:

```yaml
model:
  d_model: 256          # Model dimension
  nhead: 8              # Number of attention heads
  num_encoder_layers: 4 # Encoder layers
  num_decoder_layers: 4 # Decoder layers
  n_modes: 6            # Number of prediction modes

data:
  obs_len: 4            # Observation timesteps (2 seconds @ 2Hz)
  pred_len: 12          # Prediction timesteps (6 seconds @ 2Hz)
  batch_size: 32

training:
  epochs: 100
  learning_rate: 0.001
  weight_decay: 0.0001
```

## Extending to Real Datasets

TrajFormer can be adapted to real-world datasets:

- **Waymo Open Motion Dataset**
- **nuScenes Prediction**
- **Argoverse 2**

Simply implement a custom dataset class following the `TrajectoryDataset` interface.

## Citation

```bibtex
@software{trajformer2026,
  author = {Rahmani, Saeed},
  title = {TrajFormer: Transformer-Based Multi-Agent Trajectory Prediction},
  year = {2026},
  url = {https://github.com/SaeedRahmani/TrajFormer}
}
```

## License

MIT License

## Author

**Saeed Rahmani**  
TU Delft  
s.rahmani@tudelft.nl

## Acknowledgments

Inspired by state-of-the-art trajectory prediction methods:
- MTR (Motion Transformer)
- Wayformer
- AgentFormer
- Scene Transformer


Features per agent:
- Position (x, y)
- Velocity (vx, vy)
- Heading angle
- Agent type (vehicle/pedestrian/cyclist)

## License

MIT License
