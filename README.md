# Overview

WGALog, a novel log-based anomaly detection framework that integrates graph representation learning with deviation-based learning.

## Environment Setup

```bash
# Create virtual environment with uv
uv venv .venv312 --python=python3.12

# Activate virtual environment
source .venv312/bin/activate  # On Windows: .venv312\Scripts\activate

# Install dependencies
chmod +x setup_env.sh
./setup_env.sh
```

## Quick Start

```bash
# Train and test on Kubelet dataset
python main.py --data Kubelet

```

## Graph Generation if not graph data structure generated.

```bash
# Generate graphs from raw log data
python preprocessing/graph_generator.py --dataset Kubelet 
```

## Project Structure

```
WGALogCode/
├── main.py                   # Main script
├── trainer.py                # Training logic
├── dataloader.py             # Data loading
├── digcn.py                  # DiGCN models
├── preprocessing/
│   └── graph_generator.py    # Graph generation
├── Data/                     # Datasets
└── outputs/                  # Results
```

