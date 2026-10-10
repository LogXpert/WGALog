import os
import numpy as np 
import torch
import torch_geometric
import os.path as osp
from typing import Callable, List, Optional
import pandas as pd
from collections import defaultdict
from torch.utils.data import Dataset, Sampler, ConcatDataset 
from torch_geometric.data import InMemoryDataset
from torch_geometric.io import read_txt_array
from torch_geometric.utils import coalesce, remove_self_loops
from torch_geometric.data import Data


def load_log_mappings(dataset_name):
    """Load graph-node-log mapping relationships"""
    mapping_path = os.path.join('Data', dataset_name, 'graph_log_mapping.csv')

    if not os.path.exists(mapping_path):
        print(f"Warning: Node mapping file not found: {mapping_path}")
        return {}

    print(f"Loading log mapping file: {mapping_path}")
    mapping_df = pd.read_csv(mapping_path)

    # Build mapping from graph ID to node labels
    graph_to_nodes = defaultdict(lambda: defaultdict(int))

    for _, row in mapping_df.iterrows():
        graph_id = row['graph_id']
        node_id = row['node_id']
        log_label = row['log_label']
        # Use max strategy: if a node corresponds to multiple logs, any anomaly makes the node anomalous
        graph_to_nodes[graph_id][node_id] = max(graph_to_nodes[graph_id][node_id], log_label)

    return graph_to_nodes

class LogGraphDataset(Dataset):
    """Extended graph dataset with node-level log labels"""

    def __init__(self, dataset, node_labels_map=None):
        self.dataset = dataset
        self.node_labels_map = node_labels_map or {}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]

        # Add node label information if available
        graph_id = data.graph_id.item() if hasattr(data, 'graph_id') else idx

        if graph_id in self.node_labels_map:
            node_labels = np.zeros(data.num_nodes)

            for node_id, label in self.node_labels_map[graph_id].items():
                if 0 <= node_id < data.num_nodes:
                    node_labels[node_id] = label

            data.node_labels = torch.tensor(node_labels, dtype=torch.float)
        else:
            data.node_labels = torch.zeros(data.num_nodes)

        return data


# Define a function to read file
def read_file(folder, prefix, name, dtype=None):
    path = osp.join(folder, f'{prefix}_{name}.txt')
    print(path)
    return read_txt_array(path, sep=',', dtype=dtype)


# Define a function to combine items into sequences
def cat(seq):
    seq = [item for item in seq if item is not None]
    seq = [item for item in seq if item.numel() > 0]
    seq = [item.unsqueeze(-1) if item.dim() == 1 else item for item in seq]
    return torch.cat(seq, dim=-1) if len(seq) > 0 else None

# Define a function to split data into batches
def split(data, batch):
    node_slice = torch.cumsum(torch.from_numpy(np.bincount(batch)), 0)
    node_slice = torch.cat([torch.tensor([0]), node_slice])

    row, _ = data.edge_index
    # print("----row----")
    # print(row)
    edge_slice = torch.cumsum(torch.from_numpy(np.bincount(batch[row])), 0)
    edge_slice = torch.cat([torch.tensor([0]), edge_slice])


    # Edge indices should start at zero for every graph.
    data.edge_index -= node_slice[batch[row]].unsqueeze(0)

    # Define slices
    slices = {'edge_index': edge_slice}

    if data.x is not None:
        slices['x'] = node_slice
    else:
        # Imitate `collate` functionality:
        data._num_nodes = torch.bincount(batch).tolist()
        data.num_nodes = batch.numel()

    if data.edge_attr is not None:
        slices['edge_attr'] = edge_slice

    if data.y is not None:
        if data.y.size(0) == batch.size(0):
            slices['y'] = node_slice
        else:
            slices['y'] = torch.arange(0, batch[-1] + 2, dtype=torch.long)

    # For second-order index
    if data.edge_index2 is not None:
        row2, _ = data.edge_index2
        edge_slice2 = torch.cumsum(torch.from_numpy(np.bincount(batch[row2])), 0)
        edge_slice2 = torch.cat([torch.tensor([0]), edge_slice2])

        # Edge indices should start at zero for every graph.
        data.edge_index2 -= node_slice[batch[row2]].unsqueeze(0)

        # Define slices
        slices['edge_index2'] = edge_slice2
        slices['edge_attr2'] = edge_slice2


    return data, slices

def inspect_raw_file(folder, prefix, name):
    path = osp.join(folder, f'{prefix}_{name}.txt')
    if os.path.exists(path):
        with open(path, 'r') as f:
            lines = f.readlines()[:10]  # Read first 10 lines
            print(f"First 10 lines of {path}:")
            for line in lines:
                print(line.strip())
    else:
        print(f"File not found: {path}")

# IMPORTANT function 1: define a function to read data from text files
def read_tu_data(folder, prefix):

    # Read edge index from adjacency matrix
    # First order adjacency matrix
    edge_index = read_file(folder, prefix, 'A', torch.long).t() - 1 

    # Second order adjacency matrix
    edge_index2 = read_file(folder, prefix, 'A2', torch.long).t() - 1 

    # # Add immediately after reading edge indices
    # print(f"Original edge_index shape: {edge_index.shape}")
    # print(f"Min value: {edge_index.min().item()}, Max value: {edge_index.max().item()}")

    # Check specific distribution of negative values
    if torch.any(edge_index < 0):
        neg_values, counts = torch.unique(edge_index[edge_index < 0], return_counts=True)
        print(f"Negative values found in edge_index: {neg_values.tolist()}")
        print(f"Counts of each negative value: {counts.tolist()}")

        # View complete edges containing negative values
        neg_edges_mask = (edge_index[0] < 0) | (edge_index[1] < 0)
        neg_edges = edge_index[:, neg_edges_mask]
        print(f"Sample of edges with negative indices (showing up to 10):")
        print(neg_edges[:, :min(10, neg_edges.shape[1])])

    # Read graph index
    batch = read_file(folder, prefix, 'graph_indicator', torch.long) - 1
    print(batch)
    print(batch.size(0))
    inspect_raw_file(folder, prefix, 'A')

    # Read node attributes
    node_attributes = torch.empty((batch.size(0), 0))

    node_attributes = read_file(folder, prefix, 'node_attributes', torch.float32)

    if node_attributes.dim() == 1:
        node_attributes = node_attributes.unsqueeze(-1)

    # Read edge attributes
    # First-order edge attributes
    edge_attributes = torch.empty((edge_index.size(1), 0))
    edge_attributes = read_file(folder, prefix, 'edge_attributes')
    if edge_attributes.dim() == 1:
        edge_attributes = edge_attributes.unsqueeze(-1)

    # Second-order edge attributes
    edge_attributes2 = torch.empty((edge_index2.size(1), 0))
    edge_attributes2 = read_file(folder, prefix, 'edge_attributes2')
    if edge_attributes2.dim() == 1:
        edge_attributes2 = edge_attributes2.unsqueeze(-1)

    # Concatenate node attributes
    x = cat([node_attributes])

    # print("-------------x------------")
    # print(x)
    # Concatenate edge attributes and edge labels
    # First-order edge attributes
    edge_attr = cat([edge_attributes])

    # Second-order edge attributes
    edge_attr2 = cat([edge_attributes2])

    # Read graph attributes or graph labels
    y = read_file(folder, prefix, 'graph_labels', torch.long)

    # Get total number of nodes for all graphs
    num_nodes = edge_index.max().item() + 1 if x is None else x.size(0)

    # Check for negative indices and filter them out
    if torch.any(edge_index < 0):
        print(f"Warning: Found negative indices in edge_index. Filtering them out.")
        valid_edges = edge_index.min(dim=0)[0] >= 0
        edge_index = edge_index[:, valid_edges]
        if edge_attr is not None:
            edge_attr = edge_attr[valid_edges]

    # Similarly check and filter second-order indices
    if torch.any(edge_index2 < 0):
        print(f"Warning: Found negative indices in edge_index2. Filtering them out.")
        valid_edges2 = edge_index2.min(dim=0)[0] >= 0
        edge_index2 = edge_index2[:, valid_edges2]
        if edge_attr2 is not None:
            edge_attr2 = edge_attr2[valid_edges2]

    edge_index, edge_attr = coalesce(edge_index, edge_attr, num_nodes)

    # Second-order   
    edge_index2, edge_attr2 = coalesce(edge_index2, edge_attr2, num_nodes)


    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.edge_index2 = edge_index2
    data.edge_attr2 = edge_attr2

    data, slices = split(data, batch)

    sizes = {
        'num_node_attributes': node_attributes.size(-1),
        'num_edge_attributes': edge_attributes.size(-1),
        'num_edge_attributes2': edge_attributes2.size(-1)
    }

    return data, slices, sizes


class ParseDataset(InMemoryDataset):

    def __init__(self,
                 root: str,
                 name: str,
                 transform: Optional[Callable] = None,
                 pre_transform: Optional[Callable] = None,
                 pre_filter: Optional[Callable] = None,
                 cleaned: bool = False):

        self.name = name
        self.cleaned = cleaned
        super().__init__(root, transform, pre_transform, pre_filter)

        load_data = torch.load(self.processed_paths[0], weights_only=False)

        self.data, self.slices, self.sizes = load_data

        num_node_attributes = self.num_node_attributes
        self.data.x = self.data.x[:, :num_node_attributes]

        num_edge_attrs = self.num_edge_attributes
        self.data.edge_attr = self.data.edge_attr[:, :num_edge_attrs]

        num_edge_attrs2 = self.num_edge_attributes2
        self.data.edge_attr2 = self.data.edge_attr2[:, :num_edge_attrs2]

    @property
    def raw_dir(self) -> str:
        name = f'Raw{"_cleaned" if self.cleaned else ""}'
        return osp.join(self.root, self.name, name)

    @property
    def processed_dir(self) -> str:
        name = f'processed{"_cleaned" if self.cleaned else ""}'
        return osp.join(self.root, self.name, name)

    @property
    def num_node_attributes(self) -> int:
        return self.sizes['num_node_attributes']

    @property
    def num_edge_attributes(self) -> int:
        return self.sizes['num_edge_attributes']

    @property
    def num_edge_attributes2(self) -> int:
        return self.sizes['num_edge_attributes2']

    @property
    def raw_file_names(self) -> List[str]:
        names = ['A', 'graph_indicator']
        return [f'{self.name}_{name}.txt' for name in names]

    @property
    def processed_file_names(self) -> str:
        return 'data.pt'

    # Remove ~/processed/ directory to run this 
    def process(self):
        self.data, self.slices, sizes = read_tu_data(self.raw_dir, self.name)

        if self.pre_filter is not None or self.pre_transform is not None:
            data_list = [self.get(idx) for idx in range(len(self))]

            if self.pre_filter is not None:
                data_list = [d for d in data_list if self.pre_filter(d)]

            if self.pre_transform is not None:
                data_list = [self.pre_transform(d) for d in data_list]

            self.data, self.slices = self.collate(data_list)
            self._data_list = None  # Reset cache.

        torch.save((self.data, self.slices, sizes), self.processed_paths[0])

    def __repr__(self) -> str:
        return f'{self.name}({len(self)})'


# Step 2: define a function to create data loader based on ParseDataset class
from torch.utils.data import Dataset, Sampler, ConcatDataset
from torch_geometric.data import DataLoader, DenseDataLoader

# Use relative path, adapt to current working directory
DATA_PATH = os.path.join(os.getcwd(), 'Data')
if not os.path.isdir(DATA_PATH):
    os.makedirs(DATA_PATH, exist_ok=True)

class GraphDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list
    def __len__(self):
            return len(self.data_list)
    def __getitem__(self, idx):
            return self.data_list[idx]

class CustomSampler(Sampler):
    def __init__(self, normal_len, anomaly_len, unlabeled_len, batch_size):
        self.normal_len = normal_len
        self.anomaly_len = anomaly_len
        self.unlabeled_len = unlabeled_len
        self.batch_size = batch_size
        self.num_batches = min(self.normal_len, self.anomaly_len) // batch_size

    def __iter__(self):
        normal_indices = torch.randperm(self.normal_len).tolist()
        anomaly_indices = torch.randperm(self.anomaly_len).tolist()
        unlabeled_indices = torch.randperm(self.unlabeled_len).tolist()
        for i in range(0, self.num_batches * self.batch_size, self.batch_size):
            batch_norm = normal_indices[i:i + self.batch_size]
            batch_anom = anomaly_indices[i:i + self.batch_size]
            # adjust anomaly indices for concat offset
            batch_anom = [idx + self.normal_len for idx in batch_anom]
            batch_indices = batch_norm + batch_anom
            if self.unlabeled_len:
                offset = self.normal_len + self.anomaly_len
                batch_indices.extend(
                    [unlabeled_indices[(i + j) % self.unlabeled_len] + offset
                     for j in range(min(self.batch_size, self.unlabeled_len))]
                )
            yield batch_indices

    def __len__(self):
        return self.num_batches

# IMPORTANT function: define a function to load dataset

def _inject_controlled_density(dataset_list, density, seed, scale=5.0):
    """Inject labeled node perturbations into abnormal graphs for density ablations.

    This is an explicit synthetic protocol: graph labels remain unchanged, while
    ``synthetic_node_labels`` records the injected node-level ground truth.
    """
    if density is None:
        return dataset_list, {"enabled": False}
    if not 0 < density <= 1:
        raise ValueError("synthetic_anomaly_density must be in (0, 1]")
    rng = np.random.default_rng(seed)
    abnormal_graphs = 0
    injected_nodes = 0
    total_abnormal_nodes = 0
    for graph in dataset_list:
        if int(graph.y.item()) != 1:
            continue
        abnormal_graphs += 1
        n = int(graph.num_nodes)
        total_abnormal_nodes += n
        k = max(1, min(n, int(np.ceil(density * n))))
        chosen = rng.choice(n, size=k, replace=False)
        node_labels = torch.zeros(n, dtype=torch.long)
        node_labels[torch.as_tensor(chosen, dtype=torch.long)] = 1
        graph.synthetic_node_labels = node_labels
        # Use a deterministic, feature-scale perturbation so density is the
        # experimental variable while preserving graph topology and labels.
        feature_scale = graph.x.detach().std(dim=0, unbiased=False).clamp_min(1e-6)
        direction = torch.ones_like(feature_scale)
        graph.x[torch.as_tensor(chosen)] += float(scale) * feature_scale * direction
        injected_nodes += k
    return dataset_list, {
        "enabled": True,
        "density": float(density),
        "injection_scale": float(scale),
        "seed": int(seed),
        "abnormal_graphs": abnormal_graphs,
        "abnormal_nodes": total_abnormal_nodes,
        "injected_nodes": injected_nodes,
    }


def load_data(data_name, dense=False, seed=1213, batch_size=64, train_fraction=0.8,
              unlabeled_fraction=0.0, synthetic_anomaly_density=None,
              density_injection_scale=5.0):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    np.random.seed(seed)
    torch.manual_seed(seed)

    raw_path = os.path.join(DATA_PATH, data_name, "Raw")
    print(f"Checking raw data path: {raw_path}")

    if not os.path.exists(raw_path):
        print(f"Raw data path does not exist: {raw_path}")
        print("Available datasets:")
        if os.path.exists(DATA_PATH):
            for item in os.listdir(DATA_PATH):
                item_path = os.path.join(DATA_PATH, item)
                if os.path.isdir(item_path):
                    print(f"  - {item}")
        raise FileNotFoundError(f"Dataset '{data_name}' not found. Raw data path does not exist: {raw_path}")

    # Check if required files exist
    required_files = ['_A.txt', '_graph_indicator.txt', '_graph_labels.txt', '_node_attributes.txt']
    missing_files = []
    for file_suffix in required_files:
        file_path = os.path.join(raw_path, f"{data_name}{file_suffix}")
        if not os.path.exists(file_path):
            missing_files.append(f"{data_name}{file_suffix}")

    if missing_files:
        print(f"Missing required files: {missing_files}")
        print("Available files in Raw directory:")
        for file in os.listdir(raw_path):
            print(f"  - {file}")
        raise FileNotFoundError(f"Missing required graph files: {missing_files}")

    print(f"Loading dataset from: {raw_path}")
    dataset_raw = ParseDataset(root=DATA_PATH, name=data_name)
    dataset_list = [data for data in dataset_raw]
    dataset_list, density_audit = _inject_controlled_density(
        dataset_list, synthetic_anomaly_density, seed, density_injection_scale
    )

   # Add graph ID attribute to each graph (if not present)
    for i, data in enumerate(dataset_list):
        if not hasattr(data, 'graph_id'):
            data.graph_id = torch.tensor([i], dtype=torch.long)

    # Split each graph-label stratum before constructing either loader. This
    # keeps the test graphs disjoint from training graphs while preserving both
    # classes for the weakly supervised objective.
    normal_list = [data for data in dataset_list if data.y.item() == 0]
    anomaly_list = [data for data in dataset_list if data.y.item() == 1]
    normal_order = np.random.permutation(len(normal_list))
    anomaly_order = np.random.permutation(len(anomaly_list))
    normal_cut = int(len(normal_list) * train_fraction)
    anomaly_cut = int(len(anomaly_list) * train_fraction)
    if normal_cut == 0 or anomaly_cut == 0 or normal_cut == len(normal_list) or anomaly_cut == len(anomaly_list):
        raise ValueError("Each label stratum needs enough graphs for disjoint train/test splits")
    train_normal = [normal_list[i] for i in normal_order[:normal_cut]]
    test_normal = [normal_list[i] for i in normal_order[normal_cut:]]
    train_anomaly = [anomaly_list[i] for i in anomaly_order[:anomaly_cut]]
    test_anomaly = [anomaly_list[i] for i in anomaly_order[anomaly_cut:]]

    print(f"Normal samples: {len(normal_list)}, Anomaly samples: {len(anomaly_list)}")
    print(f"Normal samples: {sum(1 for data in dataset_list if data.y.item()==0)}")
    print(f"Anomaly samples: {sum(1 for data in dataset_list if data.y.item()==1)}")

    if not 0.0 <= unlabeled_fraction < 1.0:
        raise ValueError("unlabeled_fraction must be in [0, 1)")
    rng = np.random.default_rng(seed + 17)
    labeled_normal, labeled_anomaly, unlabeled = [], [], []
    audit_rows = []
    for label, graphs, target in ((0, train_normal, labeled_normal), (1, train_anomaly, labeled_anomaly)):
        count = min(int(len(graphs) * unlabeled_fraction), max(0, len(graphs) - 1))
        chosen = set(rng.choice(len(graphs), size=count, replace=False).tolist()) if count else set()
        for idx, graph in enumerate(graphs):
            item = graph.clone()
            graph_id = int(item.graph_id.item())
            if idx in chosen:
                item.train_label = item.y.clone()
                item.y = torch.tensor([-1], dtype=torch.long)
                unlabeled.append(item)
                visible = -1
            else:
                target.append(item)
                visible = label
            audit_rows.append({"graph_id": graph_id, "original_label": label,
                               "visible_train_label": visible})
    normal_dataset = GraphDataset(labeled_normal)
    anomaly_dataset = GraphDataset(labeled_anomaly)
    unlabeled_dataset = GraphDataset(unlabeled)
    concat_dataset = ConcatDataset([normal_dataset, anomaly_dataset, unlabeled_dataset])
    sampler = CustomSampler(len(normal_dataset), len(anomaly_dataset), len(unlabeled_dataset), batch_size)
  # Training set loader, each batch contains batch_size normal + batch_size anomaly
    train_dataset = concat_dataset  # For create_loaders train_loader
    train_sampler = sampler

    # Test data is the held-out remainder of both strata. No graph is shared
    # with the training dataset.
    test_dataset = test_normal + test_anomaly
    train_graph_ids = {int(data.graph_id.item()) for data in train_normal + train_anomaly}
    test_graph_ids = {int(data.graph_id.item()) for data in test_dataset}
    if train_graph_ids & test_graph_ids:
        raise RuntimeError("Graph split leakage detected: train and test graph IDs overlap")

    split_audit = {"unlabeled_fraction": unlabeled_fraction,
                   "synthetic_density": density_audit,
                   "train_labeled_normal": len(normal_dataset),
                   "train_labeled_anomaly": len(anomaly_dataset),
                   "train_unlabeled": len(unlabeled_dataset),
                   "rows": audit_rows}
    return train_dataset, train_sampler, test_dataset, dataset_raw, split_audit



# Define a function as dataloader
def create_loaders(data_name,
                   batch_size=64, 
                   dense=False, 
                   data_seed=1213,
                   train_fraction=0.8, unlabeled_fraction=0.0,
                   synthetic_anomaly_density=None,
                   density_injection_scale=5.0):

    node_labels_map = load_log_mappings(data_name)

    # Generate training and test datasets
    train_dataset, train_sampler, test_dataset, dataset_raw, split_audit = load_data(
        data_name=data_name,
        dense=dense,
        seed=data_seed,
        batch_size=batch_size,
        train_fraction=train_fraction, unlabeled_fraction=unlabeled_fraction,
        synthetic_anomaly_density=synthetic_anomaly_density,
        density_injection_scale=density_injection_scale
    )

    train_dataset_with_labels = LogGraphDataset(train_dataset)
    test_dataset_with_labels = LogGraphDataset(test_dataset, node_labels_map)

    # Display dataset information
    print("Dataset distribution:")
    if isinstance(train_dataset, ConcatDataset):
        train_length = len(train_dataset)
        train_normal = sum(1 for i in range(train_length) 
                         if isinstance(train_dataset, ConcatDataset) and 
                         i < len(train_dataset.datasets[0]))
        train_anomaly = train_length - train_normal
        print(f"Training set: {train_length} graphs, normal: {train_normal}, anomaly: {train_anomaly}")
    else:
        labels = np.array([data.y.item() for data in train_dataset])
        label_dist = [f'{(labels==c).sum()}' for c in [0,1]]
        print(f"Training set: {len(train_dataset)} graphs, distribution: {label_dist}")

    labels = np.array([data.y.item() for data in test_dataset])
    label_dist = [f'{(labels==c).sum()}' for c in [0,1]]
    print(f"Test set: {len(test_dataset)} graphs, distribution: {label_dist}")

    Loader = DenseDataLoader if dense else DataLoader
    num_workers = 0

        # Create training and test data loaders
    # CustomSampler yields balanced batches with labels in no assumed order;
    # the trainer uses batch.y to form the normal/mixed masks.
    train_loader = Loader(
        train_dataset_with_labels,
        batch_sampler=train_sampler,
        pin_memory=True,
        num_workers=num_workers
    )

    test_loader = Loader(
        test_dataset_with_labels, 
        batch_size=batch_size, 
        shuffle=False, 
        pin_memory=True, 
        num_workers=num_workers
    )
    num_features = dataset_raw.data.x.size(1) if dataset_raw.data.x is not None else 0

    return (train_loader, test_loader, num_features, train_dataset_with_labels,
            test_dataset_with_labels, dataset_raw, split_audit)
