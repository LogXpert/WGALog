# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# Adjacency matrix utilities for graph processing in Logs2Graph
# """
import os
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.utils import add_remaining_self_loops, add_self_loops, remove_self_loops
from torch_scatter import scatter_add
import scipy

import os.path as osp
import numpy as np
import scipy.sparse as sp
import networkx as nx
import pandas as pd
import os
import torch

import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, is_undirected, to_networkx
from networkx.algorithms.components import is_weakly_connected

from torch_geometric.utils import add_remaining_self_loops, add_self_loops, remove_self_loops
from torch_scatter import scatter_add
import scipy


def get_undirected_adj(edge_index, num_nodes, dtype):
    edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                    device=edge_index.device)
    fill_value = 1
    edge_index, edge_weight = add_self_loops(
        edge_index, edge_weight, fill_value, num_nodes)

    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


def get_pr_directed_adj(alpha, edge_index, num_nodes, dtype, edge_weight = None):
    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                     device=edge_index.device)
    else:
        edge_weight = torch.FloatTensor(edge_weight).to(edge_index.device)
        
    fill_value = 1
    edge_index, edge_weight = add_self_loops(
        edge_index, edge_weight, fill_value, num_nodes)  
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv = deg.pow(-1.0)
    deg_inv[deg_inv == float('inf')] = 0
    p = deg_inv[row] * edge_weight 
    p_dense = torch.sparse.FloatTensor(edge_index, p, torch.Size([num_nodes,num_nodes])).to_dense()
    
    # pagerank p
    p_pr = (1.0-alpha) * p_dense + alpha / num_nodes * torch.ones((num_nodes,num_nodes), dtype=dtype, device=p.device)


    eig_value, left_vector = scipy.linalg.eig(p_pr.numpy(),left=True,right=False)
    eig_value = torch.from_numpy(eig_value.real)
    left_vector = torch.from_numpy(left_vector.real)
    val, ind = eig_value.sort(descending=True)
    
    # assert val[0] == 1.0

    pi = left_vector[:,ind[0]] # choose the largest eig vector
    pi = pi/pi.sum()  # norm pi

    # Note that by scaling the vectors, even the sign can change. That's why positive and negative elements might get flipped.
    assert len(pi[pi<0]) == 0

    pi_inv_sqrt = pi.pow(-0.5)
    pi_inv_sqrt[pi_inv_sqrt == float('inf')] = 0
    pi_inv_sqrt = pi_inv_sqrt.diag()
    pi_sqrt = pi.pow(0.5)
    pi_sqrt[pi_sqrt == float('inf')] = 0
    pi_sqrt = pi_sqrt.diag()

    # L_pr
    L = (torch.mm(torch.mm(pi_sqrt, p_pr), pi_inv_sqrt) + torch.mm(torch.mm(pi_inv_sqrt, p_pr.t()), pi_sqrt)) / 2.0

    # make nan to 0
    L[torch.isnan(L)] = 0

    # # let little possbility connection to 0, make L sparse
    # L[ L < (1/num_nodes)] = 0
    # L[ L < 5e-4] = 0

    # transfer dense L to sparse
    L_indices = torch.nonzero(L,as_tuple=False).t()
    L_values = L[L_indices[0], L_indices[1]]
    edge_index = L_indices
    edge_weight = L_values

    # row normalization
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

def get_appr_directed_adj_keep_attr(alpha, edge_index, num_nodes, dtype, edge_weight=None):
    
    ##if edge_weight is not given
    edge_weight = torch.flatten(edge_weight)

    print(edge_weight)
    
    fill_value = 1
    
    edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value, num_nodes) 
    
    edge_attr = edge_weight
    
    return edge_index, edge_attr
    
    print(edge_weight)
    
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes) 
    deg_inv = deg.pow(-1.0) 
    deg_inv[deg_inv == float('inf')] = 0
    p = deg_inv[row] * edge_weight 

    # personalized pagerank p
    p_dense = torch.sparse.FloatTensor(edge_index, p, torch.Size([num_nodes,num_nodes])).to_dense()
    p_v = torch.zeros(torch.Size([num_nodes+1,num_nodes+1]))
    p_v[0:num_nodes,0:num_nodes] = (1-alpha) * p_dense
    p_v[num_nodes,0:num_nodes] = 1.0 / num_nodes
    p_v[0:num_nodes,num_nodes] = alpha
    p_v[num_nodes,num_nodes] = 0.0
    p_ppr = p_v 

    eig_value, left_vector = scipy.linalg.eig(p_ppr.numpy(),left=True,right=False)
    eig_value = torch.from_numpy(eig_value.real)
    left_vector = torch.from_numpy(left_vector.real)
    val, ind = eig_value.sort(descending=True)

    pi = left_vector[:,ind[0]] # choose the largest eig vector
    pi = pi[0:num_nodes]
    p_ppr = p_dense
    pi = pi/pi.sum()  # norm pi

    # Note that by scaling the vectors, even the sign can change. That's why positive and negative elements might get flipped.
    assert len(pi[pi<0]) == 0

    pi_inv_sqrt = pi.pow(-0.5)
    pi_inv_sqrt[pi_inv_sqrt == float('inf')] = 0
    pi_inv_sqrt = pi_inv_sqrt.diag()
    pi_sqrt = pi.pow(0.5)
    pi_sqrt[pi_sqrt == float('inf')] = 0
    pi_sqrt = pi_sqrt.diag()

    # L_appr
    L = (torch.mm(torch.mm(pi_sqrt, p_ppr), pi_inv_sqrt) + torch.mm(torch.mm(pi_inv_sqrt, p_ppr.t()), pi_sqrt)) / 2.0

    # make nan to 0
    L[torch.isnan(L)] = 0

    # transfer dense L to sparse
    L_indices = torch.nonzero(L,as_tuple=False).t()
    L_values = L[L_indices[0], L_indices[1]]
    edge_index = L_indices
    edge_weight = L_values
    
    print(edge_weight)

    # row normalization
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    return edge_index, edge_weight 




def get_appr_directed_adj(alpha, edge_index, num_nodes, dtype, edge_weight=None):
    
    ##if edge_weight is not given
    if edge_weight ==None:
        edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                     device=edge_index.device)
    else:
        edge_weight = torch.flatten(edge_weight)
        
    # print("\n-------edge_weight in get_appr_directed_adj()----------")
    # print(edge_weight)
    
    fill_value = 1
    # print("-------edge_index in get_appr_directed_adj() before----------")
    # print(edge_index)
    edge_index, edge_weight = add_self_loops(
        edge_index, edge_weight, fill_value, num_nodes)  
    # print("-------edge_index in get_appr_directed_adj() after----------")
    # print(edge_index)
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes) 
    deg_inv = deg.pow(-1.0) 
    deg_inv[deg_inv == float('inf')] = 0
    p = deg_inv[row] * edge_weight 

    # personalized pagerank p
    p_dense = torch.sparse.FloatTensor(edge_index, p, torch.Size([num_nodes,num_nodes])).to_dense()
    p_v = torch.zeros(torch.Size([num_nodes+1,num_nodes+1]))
    p_v[0:num_nodes,0:num_nodes] = (1-alpha) * p_dense
    p_v[num_nodes,0:num_nodes] = 1.0 / num_nodes
    p_v[0:num_nodes,num_nodes] = alpha
    p_v[num_nodes,num_nodes] = 0.0
    p_ppr = p_v 

    eig_value, left_vector = scipy.linalg.eig(p_ppr.numpy(),left=True,right=False)
    eig_value = torch.from_numpy(eig_value.real)
    left_vector = torch.from_numpy(left_vector.real)
    val, ind = eig_value.sort(descending=True)

    pi = left_vector[:,ind[0]] # choose the largest eig vector
    pi = pi[0:num_nodes]
    p_ppr = p_dense
    pi = pi/pi.sum()  # norm pi

    # Note that by scaling the vectors, even the sign can change. That's why positive and negative elements might get flipped.
    assert len(pi[pi<0]) == 0

    pi_inv_sqrt = pi.pow(-0.5)
    pi_inv_sqrt[pi_inv_sqrt == float('inf')] = 0
    pi_inv_sqrt = pi_inv_sqrt.diag()
    pi_sqrt = pi.pow(0.5)
    pi_sqrt[pi_sqrt == float('inf')] = 0
    pi_sqrt = pi_sqrt.diag()

    # L_appr
    L = (torch.mm(torch.mm(pi_sqrt, p_ppr), pi_inv_sqrt) + torch.mm(torch.mm(pi_inv_sqrt, p_ppr.t()), pi_sqrt)) / 2.0

    # make nan to 0
    L[torch.isnan(L)] = 0

    # transfer dense L to sparse
    L_indices = torch.nonzero(L,as_tuple=False).t()
    L_values = L[L_indices[0], L_indices[1]]
    edge_index = L_indices
    edge_weight = L_values

    # row normalization
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

def get_second_directed_adj(edge_index, num_nodes, dtype, edge_weight= None):
    
        ##if edge_weight is not given
    if edge_weight ==None:
        edge_weight = torch.ones((edge_index.size(1)), dtype=dtype, device=edge_index.device)
    else:
        edge_weight = torch.flatten(edge_weight)

    ##original code is not good 
    
    # edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
    #                                 device=edge_index.device)
    
    
    fill_value = 1
    edge_index, edge_weight = add_self_loops(
        edge_index, edge_weight, fill_value, num_nodes)
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv = deg.pow(-1)
    deg_inv[deg_inv == float('inf')] = 0
    p = deg_inv[row] * edge_weight 
    p_dense = torch.sparse.FloatTensor(edge_index, p, torch.Size([num_nodes,num_nodes])).to_dense()
    
    L_in = torch.mm(p_dense.t(), p_dense)
    L_out = torch.mm(p_dense, p_dense.t())
    
    L_in_hat = L_in
    L_out_hat = L_out

    L_in_hat[L_out == 0] = 0
    L_out_hat[L_in == 0] = 0

    # L^{(2)}
    L = (L_in_hat + L_out_hat) / 2.0

    L[torch.isnan(L)] = 0
    L_indices = torch.nonzero(L,as_tuple=False).t()
    L_values = L[L_indices[0], L_indices[1]]
    edge_index = L_indices
    edge_weight = L_values
    
    # row normalization
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

# def get_undirected_adj(edge_index, num_nodes, dtype):
#     edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
#                                     device=edge_index.device)
#     fill_value = 1
#     edge_index, edge_weight = add_self_loops(
#         edge_index, edge_weight, fill_value, num_nodes)

#     row, col = edge_index
#     deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
#     deg_inv_sqrt = deg.pow(-0.5)
#     deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

#     return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

# def get_appr_directed_adj(alpha, edge_index, num_nodes, dtype, edge_weight=None):
    
#     ##if edge_weight is not given
#     if edge_weight ==None:
#         edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
#                                      device=edge_index.device)
#     else:
#         edge_weight = torch.flatten(edge_weight)
        
#     # print("\n-------edge_weight in get_appr_directed_adj()----------")
#     # print(edge_weight)
    
#     fill_value = 1
#     # print("-------edge_index in get_appr_directed_adj() before----------")
#     # print(edge_index)
#     edge_index, edge_weight = add_self_loops(
#         edge_index, edge_weight, fill_value, num_nodes)  
#     # print("-------edge_index in get_appr_directed_adj() after----------")
#     # print(edge_index)
#     row, col = edge_index
#     deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes) 
#     deg_inv = deg.pow(-1.0) 
#     deg_inv[deg_inv == float('inf')] = 0
#     p = deg_inv[row] * edge_weight 

#     # personalized pagerank p
#     p_dense = torch.sparse.FloatTensor(edge_index, p, torch.Size([num_nodes,num_nodes])).to_dense()
#     p_v = torch.zeros(torch.Size([num_nodes+1,num_nodes+1]))
#     p_v[0:num_nodes,0:num_nodes] = (1-alpha) * p_dense
#     p_v[num_nodes,0:num_nodes] = 1.0 / num_nodes
#     p_v[0:num_nodes,num_nodes] = alpha
#     p_v[num_nodes,num_nodes] = 0.0
#     p_ppr = p_v 

#     eig_value, left_vector = scipy.linalg.eig(p_ppr.numpy(),left=True,right=False)
#     eig_value = torch.from_numpy(eig_value.real)
#     left_vector = torch.from_numpy(left_vector.real)
#     val, ind = eig_value.sort(descending=True)

#     pi = left_vector[:,ind[0]] # choose the largest eig vector
#     pi = pi[0:num_nodes]
#     p_ppr = p_dense
#     pi = pi/pi.sum()  # norm pi

#     # Note that by scaling the vectors, even the sign can change. That's why positive and negative elements might get flipped.
#     assert len(pi[pi<0]) == 0

#     pi_inv_sqrt = pi.pow(-0.5)
#     pi_inv_sqrt[pi_inv_sqrt == float('inf')] = 0
#     pi_inv_sqrt = pi_inv_sqrt.diag()
#     pi_sqrt = pi.pow(0.5)
#     pi_sqrt[pi_sqrt == float('inf')] = 0
#     pi_sqrt = pi_sqrt.diag()

#     # L_appr
#     L = (torch.mm(torch.mm(pi_sqrt, p_ppr), pi_inv_sqrt) + torch.mm(torch.mm(pi_inv_sqrt, p_ppr.t()), pi_sqrt)) / 2.0

#     # make nan to 0
#     L[torch.isnan(L)] = 0

#     # transfer dense L to sparse
#     L_indices = torch.nonzero(L,as_tuple=False).t()
#     L_values = L[L_indices[0], L_indices[1]]
#     edge_index = L_indices
#     edge_weight = L_values

#     # row normalization
#     row, col = edge_index
#     deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
#     deg_inv_sqrt = deg.pow(-0.5)
#     deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

#     return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


def get_adjacency_matrix(edge_index, n_nodes):
     """
     Convert edge_index to sparse adjacency matrix
    
     Parameters:
     -----------
     edge_index : torch.Tensor
         Edge index tensor of shape [2, num_edges]
     n_nodes : int
         Number of nodes in the graph
        
     Returns:
     --------
     adj : scipy.sparse.csr_matrix
         Sparse adjacency matrix
     """
     # Convert to numpy for scipy compatibility
     if isinstance(edge_index, torch.Tensor):
         edge_index = edge_index.numpy()
    
     # Create sparse adjacency matrix
     adj = sp.csr_matrix(
         (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
         shape=(n_nodes, n_nodes)
     )
    
     return adj

# def get_second_directed_adj(edge_index, num_nodes, dtype, edge_weight= None):
    
#         ##if edge_weight is not given
#     if edge_weight ==None:
#         edge_weight = torch.ones((edge_index.size(1)), dtype=dtype, device=edge_index.device)
#     else:
#         edge_weight = torch.flatten(edge_weight)

#     ##original code is not good 
    
#     # edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
#     #                                 device=edge_index.device)
    
    
#     fill_value = 1
#     edge_index, edge_weight = add_self_loops(
#         edge_index, edge_weight, fill_value, num_nodes)
#     row, col = edge_index
#     deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
#     deg_inv = deg.pow(-1)
#     deg_inv[deg_inv == float('inf')] = 0
#     p = deg_inv[row] * edge_weight 
#     p_dense = torch.sparse.FloatTensor(edge_index, p, torch.Size([num_nodes,num_nodes])).to_dense()
    
#     L_in = torch.mm(p_dense.t(), p_dense)
#     L_out = torch.mm(p_dense, p_dense.t())
    
#     L_in_hat = L_in
#     L_out_hat = L_out

#     L_in_hat[L_out == 0] = 0
#     L_out_hat[L_in == 0] = 0

#     # L^{(2)}
#     L = (L_in_hat + L_out_hat) / 2.0

#     L[torch.isnan(L)] = 0
#     L_indices = torch.nonzero(L,as_tuple=False).t()
#     L_values = L[L_indices[0], L_indices[1]]
#     edge_index = L_indices
#     edge_weight = L_values
    
#     # row normalization
#     row, col = edge_index
#     deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
#     deg_inv_sqrt = deg.pow(-0.5)
#     deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

#     return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

# def normalize_adjacency(adj):
#     """
#     Normalize adjacency matrix: D^{-1/2} A D^{-1/2}
    
#     Parameters:
#     -----------
#     adj : scipy.sparse.csr_matrix
#         Sparse adjacency matrix
        
#     Returns:
#     --------
#     normalized_adj : scipy.sparse.csr_matrix
#         Normalized adjacency matrix
#     """
#     # Add self-loops
#     adj = adj + sp.eye(adj.shape[0])
    
#     # Calculate degree matrix
#     rowsum = np.array(adj.sum(1))
#     d_inv_sqrt = np.power(rowsum, -0.5).flatten()
#     d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
#     d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    
#     # Normalized adjacency
#     normalized_adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
    
#     return normalized_adj


# def get_in_out_degree(adj):
#     """
#     Compute in-degree and out-degree matrices for directed graph
    
#     Parameters:
#     -----------
#     adj : scipy.sparse.csr_matrix
#         Sparse adjacency matrix
        
#     Returns:
#     --------
#     in_degree : scipy.sparse.csr_matrix
#         In-degree matrix
#     out_degree : scipy.sparse.csr_matrix
#         Out-degree matrix
#     """
#     # Compute in-degree and out-degree
#     in_degree = np.array(adj.sum(0)).flatten()
#     out_degree = np.array(adj.sum(1)).flatten()
    
#     # Handle zeros to avoid division by zero
#     in_degree[in_degree == 0] = 1
#     out_degree[out_degree == 0] = 1
    
#     # Create diagonal matrices
#     in_degree = sp.diags(1.0 / in_degree)
#     out_degree = sp.diags(1.0 / out_degree)
    
#     return in_degree, out_degree


# def get_ib_subgraph(adj):
#     """
#     Compute in-between subgraph adjacency: A_in * A_out
#     Used in DiGCN for directed graph message passing
    
#     Parameters:
#     -----------
#     adj : scipy.sparse.csr_matrix
#         Sparse adjacency matrix
        
#     Returns:
#     --------
#     ib_subgraph : scipy.sparse.csr_matrix
#         In-between subgraph adjacency matrix
#     """
#     # Compute in-degree and out-degree matrices
#     in_degree, out_degree = get_in_out_degree(adj)
    
#     # Add self-loops
#     adj_with_loop = adj + sp.eye(adj.shape[0])
    
#     # Compute in-between subgraph
#     ib_subgraph = adj_with_loop.dot(in_degree).dot(adj_with_loop.transpose()).dot(out_degree)
    
#     return ib_subgraph


# def read_tu_data(path, dataset_name, adj_type='ib'):
#     """
#     Read TU-format graph data from temporary directory and process adjacency
    
#     Parameters:
#     -----------
#     path : str
#         Path to directory containing graph files
#     dataset_name : str
#         Name of the dataset
#     adj_type : str, optional
#         Type of adjacency processing to perform. Options:
#         - 'ib': In-between subgraph (default)
#         - 'normal': Standard normalized adjacency
#         - 'raw': Raw adjacency without normalization
        
#     Returns:
#     --------
#     data : torch_geometric.data.Data
#         Processed graph data
#     empty_flag : bool
#         True if graph is empty, False otherwise
#     """
#     # Check file existence
#     file_path = os.path.join(path, f"{dataset_name}_A.txt")
#     if not os.path.exists(file_path):
#         return None, True
    
#     # Read edge index
#     try:
#         edge_index = np.loadtxt(file_path, delimiter=',', dtype=int)
#         if edge_index.size == 0:
#             return None, True
            
#         # Adjust for 1-indexing in TU format
#         edge_index = edge_index - 1
#         edge_index = edge_index.T  # Convert to PyG format [2, num_edges]
#     except (ValueError, FileNotFoundError):
#         return None, True
    
#     # Read edge attributes
#     try:
#         edge_attr_path = os.path.join(path, f"{dataset_name}_edge_attributes.txt")
#         if os.path.exists(edge_attr_path):
#             edge_attr = np.loadtxt(edge_attr_path, delimiter=',')
#             if edge_attr.ndim == 1:
#                 edge_attr = edge_attr.reshape(-1, 1)
#         else:
#             edge_attr = np.ones((edge_index.shape[1], 1))
#     except (ValueError, FileNotFoundError):
#         edge_attr = np.ones((edge_index.shape[1], 1))
    
#     # Read node attributes
#     try:
#         node_attr_path = os.path.join(path, f"{dataset_name}_node_attributes.txt")
#         if os.path.exists(node_attr_path):
#             node_attr = np.loadtxt(node_attr_path, delimiter=',')
#             if node_attr.ndim == 1:
#                 node_attr = node_attr.reshape(-1, 1)
#         else:
#             # Determine number of nodes from edge index
#             num_nodes = max(edge_index.flatten()) + 1
#             node_attr = np.ones((num_nodes, 1))
#     except (ValueError, FileNotFoundError):
#         # Determine number of nodes from edge index
#         num_nodes = max(edge_index.flatten()) + 1
#         node_attr = np.ones((num_nodes, 1))
    
#     # Read graph labels
#     try:
#         label_path = os.path.join(path, f"{dataset_name}_graph_labels.txt")
#         if os.path.exists(label_path):
#             graph_label = np.loadtxt(label_path, delimiter=',', dtype=int)
#             graph_label = int(graph_label.item())
#         else:
#             graph_label = 0
#     except (ValueError, FileNotFoundError):
#         graph_label = 0
    
#     # Prepare adjacency matrix for different types
#     num_nodes = node_attr.shape[0]
#     adj = get_adjacency_matrix(edge_index, num_nodes)
    
#     # Process adjacency based on specified type
#     edge_index2 = None
#     edge_attr2 = None
    
#     if adj_type == 'ib':
#         # Compute in-between subgraph
#         ib_adj = get_ib_subgraph(adj)
        
#         # Convert to edge index format
#         ib_edges = sp.coo_matrix(ib_adj)
#         edge_index2 = np.vstack((ib_edges.row, ib_edges.col))
#         edge_attr2 = ib_edges.data.reshape(-1, 1)
    
#     elif adj_type == 'normal':
#         # Normalize adjacency
#         norm_adj = normalize_adjacency(adj)
        
#         # Update edge attributes with normalized values
#         norm_edges = sp.coo_matrix(norm_adj)
#         edge_index = np.vstack((norm_edges.row, norm_edges.col))
#         edge_attr = norm_edges.data.reshape(-1, 1)
    
#     # Convert to PyTorch tensors
#     edge_index = torch.tensor(edge_index, dtype=torch.long)
#     edge_attr = torch.tensor(edge_attr, dtype=torch.float)
#     x = torch.tensor(node_attr, dtype=torch.float)
#     y = torch.tensor([graph_label], dtype=torch.long)
    
#     # Create Data object
#     data = Data(
#         x=x,
#         edge_index=edge_index,
#         edge_attr=edge_attr,
#         y=y
#     )
    
#     # Add in-between subgraph data if available
#     if edge_index2 is not None:
#         data.edge_index2 = torch.tensor(edge_index2, dtype=torch.long)
#         data.edge_attr2 = torch.tensor(edge_attr2, dtype=torch.float)
    
#     return data, False


# def compute_higher_order_adjacency(adj, order=2):
#     """
#     Compute higher-order adjacency matrix: A^k
    
#     Parameters:
#     -----------
#     adj : scipy.sparse.csr_matrix
#         Sparse adjacency matrix
#     order : int, optional
#         Order of the adjacency matrix (default: 2)
        
#     Returns:
#     --------
#     higher_adj : scipy.sparse.csr_matrix
#         Higher-order adjacency matrix
#     """
#     # Initialize with original adjacency
#     higher_adj = adj.copy()
    
#     # Compute A^k
#     for _ in range(order - 1):
#         higher_adj = higher_adj.dot(adj)
    
#     return higher_adj


# def get_directed_laplacian(adj):
#     """
#     Compute directed graph Laplacian: I - D^{-1/2} A D^{-1/2}
    
#     Parameters:
#     -----------
#     adj : scipy.sparse.csr_matrix
#         Sparse adjacency matrix
        
#     Returns:
#     --------
#     laplacian : scipy.sparse.csr_matrix
#         Directed graph Laplacian
#     """
#     # Normalize adjacency
#     norm_adj = normalize_adjacency(adj)
    
#     # Compute Laplacian
#     identity = sp.eye(adj.shape[0], format='csr')
#     laplacian = identity - norm_adj
    
#     return laplacian


# def convert_to_geometric_data(edge_index, edge_attr, node_attr, graph_label):
#     """
#     Convert raw graph data to PyTorch Geometric Data object
    
#     Parameters:
#     -----------
#     edge_index : numpy.ndarray
#         Edge index array of shape [2, num_edges]
#     edge_attr : numpy.ndarray
#         Edge attributes array of shape [num_edges, num_features]
#     node_attr : numpy.ndarray
#         Node attributes array of shape [num_nodes, num_features]
#     graph_label : int
#         Graph label
        
#     Returns:
#     --------
#     data : torch_geometric.data.Data
#         PyTorch Geometric Data object
#     """
#     # Convert to PyTorch tensors
#     edge_index = torch.tensor(edge_index, dtype=torch.long)
#     edge_attr = torch.tensor(edge_attr, dtype=torch.float)
#     x = torch.tensor(node_attr, dtype=torch.float)
#     y = torch.tensor([graph_label], dtype=torch.long)
    
#     # Create Data object
#     data = Data(
#         x=x,
#         edge_index=edge_index,
#         edge_attr=edge_attr,
#         y=y
#     )
    
#     return data


# def get_edge_list_from_adjacency(adj):
#     """
#     Convert adjacency matrix to edge list
    
#     Parameters:
#     -----------
#     adj : scipy.sparse.csr_matrix
#         Sparse adjacency matrix
        
#     Returns:
#     --------
#     edge_index : numpy.ndarray
#         Edge index array of shape [2, num_edges]
#     edge_weight : numpy.ndarray
#         Edge weight array of shape [num_edges]
#     """
#     # Convert to COO format for easy access to indices and data
#     adj_coo = adj.tocoo()
    
#     # Extract row and column indices
#     edge_index = np.vstack((adj_coo.row, adj_coo.col))
    
#     # Extract edge weights
#     edge_weight = adj_coo.data
    
#     return edge_index, edge_weight
