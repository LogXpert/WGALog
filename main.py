#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import yaml
import torch
import numpy as np
from datetime import datetime
import pickle
import logging
from collections import defaultdict
import pandas as pd

from preprocessing.graph_generator import generate_graphs
from digcn import DiGCN, DiGCN_IB_Sum

from trainer import get_trainer
from dataloader import create_loaders
from sklearn.metrics import precision_score, recall_score, f1_score

from trainer import MeanTrainer

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        
    def __call__(self, score):
        if self.mode == 'min':
            # For minimization (like loss), convert to maximization
            score = -score
            
        if self.best_score is None:
            self.best_score = score
            return False
        elif score > self.best_score + self.min_delta:
            # Improvement found
            self.best_score = score
            self.counter = 0
            return False
        else:
            # No improvement
            self.counter += 1
            if self.counter >= self.patience:
                return True
            return False
 

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Logs2Graph: Log Anomaly Detection with GNNs')
    
    # Dataset configuration
    parser.add_argument('--data', type=str, default='Kubelet',
                        choices=['Hadoop', 'Spirit','Thunderbird', 'Kubelet'],
                        help='Dataset to use')
    parser.add_argument('--regenerate_graphs', action='store_true',
                        help='Whether to regenerate graphs from log data')
    
    # Model configuration
    parser.add_argument('--model', type=str, default='DiGCN',
                        choices=['DiGCN', 'GIN', 'DiGCN_IB_Sum'],
                        help='Model architecture to use')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension size')
    parser.add_argument('--layers', type=int, default=2,
                        help='Number of hidden layers')
    parser.add_argument('--bias', action='store_true', default=False,
                        help='Whether to use bias terms in the GNN')
    parser.add_argument('--aggregation', type=str, default='Mean',
                        choices=['Mean', 'Max', 'Sum'],
                        help='Type of graph level aggregation')
    
    # Training configuration
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay regularization')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Alpha parameter for training')
    parser.add_argument('--beta', type=float, default=0.0,
                        help='Beta parameter for training')
    
    # System configuration
    parser.add_argument('--device', type=int, default=0,
                        help='GPU device ID, -1 for CPU')
    parser.add_argument('--data_seed', type=int, default=421,
                        help='Random seed for data splitting')
    parser.add_argument('--model_seed', type=int, default=0,
                        help='Random seed for model initialization')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Directory to save outputs')
    
    return parser.parse_args()

def save_results(output_path, results, args, best_epoch):
    """
    Save experiment results and configuration to disk
    
    Parameters:
    -----------
    output_path : str
        Path where to save the results
    results : list
        List of dictionaries containing results for each epoch
    args : dict
        Dictionary of arguments/parameters used for the experiment
    best_epoch : int
        Index of the best epoch
    """
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Prepare data to save
    data = {
        'results': results,
        'args': args,
        'best_epoch': best_epoch,
        'best_result': results[best_epoch],
    }
    
    # Convert PyTorch tensors to CPU numpy arrays for better serialization
    for epoch_result in data['results']:
        for key, value in epoch_result.items():
            if isinstance(value, torch.Tensor):
                epoch_result[key] = value.cpu().numpy()
    
    # Save to disk
    try:
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Results saved to {output_path}")
    except Exception as e:
        print(f"Error saving results: {e}")
        # Try alternate location if the original path fails
        alternate_path = os.path.join(os.path.expanduser("~"), "logs2graph_results.pkl")
        try:
            with open(alternate_path, 'wb') as f:
                pickle.dump(data, f)
            print(f"Results saved to alternate location: {alternate_path}")
        except Exception as e2:
            print(f"Failed to save results to alternate location: {e2}")
    
    # Also save a summary text file for quick reference
    try:
        summary_path = output_path.replace('.pkl', '_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f"Experiment Summary\n")
            f.write(f"=================\n\n")
            f.write(f"Model: {args['model']}\n")
            f.write(f"Dataset: {args['data']}\n")
            f.write(f"Aggregation: {args['aggregation']}\n\n")
            
            f.write(f"Best epoch: {best_epoch}\n")
            f.write(f"AP: {results[best_epoch]['ap']:.6f}\n")
            f.write(f"ROC-AUC: {results[best_epoch]['roc_auc']:.6f}\n\n")
            f.write(f"Epoch-wise Results:\n")
            f.write(f"{'Epoch':>5} {'Loss':>10} {'AP':>10} {'AUC':>10} {'Prec':>10} {'Recall':>10} {'F1':>10}\n")
            for r in results:
                f.write(f"{r['epoch']:>5} {r.get('avg_loss', 0):>10.4f} {r['ap']:>10.4f} {r['roc_auc']:>10.4f} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f}\n")
            f.write("\n")
            f.write(f"Configuration:\n")
            for key, value in args.items():
                f.write(f"  {key}: {value}\n")
        
        print(f"Summary saved to {summary_path}")
    except Exception as e:
        print(f"Error saving summary: {e}")

# Load node labels
def load_node_labels(dataset_name):
    """Load node ground truth labels"""
    mapping_path = os.path.join('Data', dataset_name, 'graph_log_mapping.csv')
    if not os.path.exists(mapping_path):
        print(f"Warning: Node mapping file not found: {mapping_path}")
        return {}
        
    mapping_df = pd.read_csv(mapping_path)
    graph_to_nodes = defaultdict(lambda: defaultdict(int))
    
    for _, row in mapping_df.iterrows():
        graph_id = row['graph_id']
        node_id = row['node_id']
        log_label = row['log_label']
        graph_to_nodes[graph_id][node_id] = max(graph_to_nodes[graph_id][node_id], log_label)
    
    return graph_to_nodes


# Node-level anomaly detection evaluation function
def evaluate_node_level(node_scores_list, node_labels_list, k_values=None, percentage=False):
    """Calculate node-level anomaly detection Precision@k, Recall@k, F1@k"""
    if k_values is None:
        k_values = [5, 10, 20]
    
    results = {k: {'precision': [], 'recall': [], 'f1': []} for k in k_values}
    
    # Iterate through each graph
    for scores, labels in zip(node_scores_list, node_labels_list):
        n_nodes = len(scores)
        n_anomalies = np.sum(labels)
        
        if n_anomalies == 0:  # Skip graphs with no anomalous nodes
            continue
            
        # Sort indices by score in descending order
        ranked_indices = np.argsort(scores)[::-1]
        
        # Calculate metrics for different k values
        for k in k_values:
            # Determine actual k value (absolute number or percentage)
            if percentage:
                actual_k = max(1, int(n_nodes * k / 100))
            else:
                actual_k = min(k, n_nodes)
                
            # Get top k predicted indices
            top_k_indices = ranked_indices[:actual_k]
            
            # Calculate metrics
            true_positives = np.sum(labels[top_k_indices])
            precision = true_positives / actual_k
            recall = true_positives / n_anomalies
            
            # Avoid division by zero
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
                
            results[k]['precision'].append(precision)
            results[k]['recall'].append(recall)
            results[k]['f1'].append(f1)
    
    # Calculate average across all graphs
    for k in k_values:
        if results[k]['precision']:  # Ensure there are results to calculate
            results[k]['precision'] = np.mean(results[k]['precision'])
            results[k]['recall'] = np.mean(results[k]['recall'])
            results[k]['f1'] = np.mean(results[k]['f1'])
        else:
            results[k]['precision'] = 0.0
            results[k]['recall'] = 0.0
            results[k]['f1'] = 0.0
            
    return results


def setup_directories(dataset_name):
    """
    Set up necessary directories for the specified dataset
    
    Parameters:
    -----------
    dataset_name : str
        Name of the dataset to set up directories for
    """
    # Define base directory - use environment variable if available, otherwise use current directory
    base_dir = os.environ.get('LOGADE_ROOT', os.path.abspath('.'))
    
    # Create standard directories
    dirs = [
        os.path.join(base_dir, 'Data', dataset_name),
        os.path.join(base_dir, 'Data', dataset_name, 'Raw'),
        os.path.join(base_dir, 'Data', dataset_name, 'Graph'),
        os.path.join(base_dir, 'outputs'),
        os.path.join(base_dir, 'logs'),
    ]
    
    # Create each directory if it doesn't exist
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)
    
    return base_dir

# Add model initialization function before main()
def get_model(model_name, num_features, hidden_dim, num_layers, bias=False):
    if model_name == 'DiGCN':
        return DiGCN(
            nfeat=num_features,
            nhid=hidden_dim,
            nlayer=num_layers,
            bias=bias
        )
    elif model_name == 'DiGCN_IB_Sum':
        from DataLoader import DiGCN_IB_Sum
        return DiGCN_IB_Sum(
            nfeat=num_features,
            nhid=hidden_dim,
            nlayer=num_layers,
            bias=bias
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

  
def main():
    """Main execution function"""
    # Parse arguments
    args = parse_arguments()
    
    # Set device
    if args.device >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}")
    else:
        device = torch.device("cpu")
    
    # Set random seeds
    torch.manual_seed(args.model_seed)
    np.random.seed(args.model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.model_seed)
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate graphs if needed
    if args.regenerate_graphs:
        print(f"Generating graphs for {args.data} dataset...")
        generate_graphs(
            dataset=args.data,
            num_samples=10000,  # Can be parameterized
            anomaly_percentage=0.05  # Dataset-specific, can be parameterized
        )
    
    # Create data loaders
    train_loader, test_loader, num_features, train_dataset, test_dataset, raw_dataset = create_loaders(
        data_name=args.data,
        batch_size=args.batch_size,
        dense=False,
        data_seed=args.data_seed
    )
    
    # Print dataset statistics
    print("Dataset statistics:")
    train_labels = np.array([data.y.item() for data in train_dataset])
    test_labels = np.array([data.y.item() for data in test_dataset])
    print(f"TRAIN: {len(train_dataset)} graphs, Normal: {(train_labels==0).sum()}, Anomaly: {(train_labels==1).sum()}")
    print(f"TEST: {len(test_dataset)} graphs, Normal: {(test_labels==0).sum()}, Anomaly: {(test_labels==1).sum()}")
    
    # Initialize model
    model = get_model(
        model_name=args.model,
        num_features=num_features,
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
        bias=args.bias
    )
    
    # Initialize optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Initialize trainer
    trainer = get_trainer(
        aggregation=args.aggregation,
        model=model,
        optimizer=optimizer,
        alpha=args.alpha,
        beta=args.beta,
        device=device
    )
    
    # Training loop
    best_ap = 0.0  # Initialize best AP value
    results = []
    early_stopping = EarlyStopping(patience=10, mode='max')  # Monitor AP

    for epoch in range(args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        
        # Train
        print("Training...")
        avg_loss, avg_lf, avg_ls = trainer.train(train_loader=train_loader)

        # Evaluate
        print("Evaluating...")
        # Evaluate overall performance
        ap, roc_auc, dists, labels, node_scores_list, abnormal_nodes_list, abnormal_graph_indices, abnormal_graph_node_indices = trainer.test(test_loader=test_loader)
        print(f"Node scores list length: {len(node_scores_list)}, Abnormal graph indices length: {len(abnormal_graph_indices)}")

        # Use score mean as threshold for binary classification evaluation
        scores_np = dists.cpu().numpy() if hasattr(dists, 'cpu') else np.array(dists)
        labels_np = labels.cpu().numpy() if hasattr(labels, 'cpu') else np.array(labels)
        threshold = scores_np.mean()
        pred_labels = (scores_np > threshold).astype(int)

        precision = precision_score(labels_np, pred_labels, pos_label=1)
        recall = recall_score(labels_np, pred_labels, pos_label=1)
        f1 = f1_score(labels_np, pred_labels, pos_label=1)

        print(f"AP: {ap:.4f}, ROC-AUC: {roc_auc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        # Record current epoch results
        epoch_result = {
            'epoch': epoch,
            'avg_loss': avg_loss, 
            'ap': ap,
            'roc_auc': roc_auc,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        results.append(epoch_result)
        
        # Save best model
        if ap > best_ap:
            best_ap = ap
            best_model_state = {
                'model_state_dict': trainer.model.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'epoch': epoch,
                'ap': ap
            }
            torch.save(best_model_state, os.path.join(args.output_dir, 'best_model.pth'))
            print(f"Best model saved! AP: {best_ap:.4f}")
        
        # Early stopping check
        if early_stopping(ap):
            print(f"Early stopping triggered at epoch {epoch}")
            print(f"Best AP achieved: {best_ap:.4f}")
            break

    # Print final best results
    if len(results) > 0:
        best_epoch_idx = np.argmax([r['ap'] for r in results])
        best_result = results[best_epoch_idx]
        print(f"\n=== FINAL BEST RESULTS ===")
        print(f"Best Epoch: {best_result['epoch']}")
        print(f"Best AP: {best_result['ap']:.6f}")
        print(f"Best ROC-AUC: {best_result['roc_auc']:.6f}")
        print(f"Best Precision: {best_result['precision']:.6f}")
        print(f"Best Recall: {best_result['recall']:.6f}")
        print(f"Best F1: {best_result['f1']:.6f}")
        print(f"==========================")
            
if __name__ == "__main__":
    main()
