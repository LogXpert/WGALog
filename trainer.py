"""
Trainer classes for graph-based anomaly detection models
"""
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import logging
from scipy.stats import norm
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import os
import warnings

logger = logging.getLogger(__name__)


class BaseTrainer:
    """
    Base trainer class that defines the common interface
    """
    def __init__(self, model, optimizer, device):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device

    def train(self, train_loader):
        """Train for one epoch"""
        raise NotImplementedError

    def test(self, test_loader):
        """Evaluate model on test set"""
        raise NotImplementedError

    def save_model(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info(f"Model loaded from {path}")


class MeanTrainer(BaseTrainer):
    def __init__(self, model, optimizer, alpha=1.0, beta=0.0, device=torch.device("cpu"), regularizer="variance", z_score_threshold=2.0, topk_nodes=5, kmeans_clusters=2, anomaly_ratio=0.3, asm_selection_mode="fixed_ratio"):
        super(MeanTrainer, self).__init__(model, optimizer, device)
        self.alpha = alpha
        self.beta = beta
        self.regularizer = regularizer
        self.center = None  
        self.node_score_mu = None   
        self.node_score_sigma = None 
        self.z_score_threshold = z_score_threshold  
        self.topk_nodes = topk_nodes  
        self.kmeans_clusters = kmeans_clusters
        self.anomaly_ratio = anomaly_ratio
        if not 0 < anomaly_ratio <= 1:
            raise ValueError("anomaly_ratio must be in (0, 1]")
        self.asm_selection_mode = asm_selection_mode

    def _fallback_count(self, num_nodes):
        """Return the explicit ASM prior count used by fixed-ratio fallback."""
        return max(1, min(num_nodes, int(self.anomaly_ratio * num_nodes)))

    def _topk(self, raw_scores, reason):
        k = self._fallback_count(raw_scores.numel())
        topk_indices = torch.topk(raw_scores, k=k).indices
        remaining = torch.tensor(
            [i for i in range(raw_scores.numel()) if i not in topk_indices.cpu().numpy()],
            device=raw_scores.device,
            dtype=torch.long,
        )
        return topk_indices, remaining, {"method": reason, "k": k, "selection_mode": self.asm_selection_mode}

    def update_gaussian_params(self, new_scores, momentum=0.9):
        """
        Update Gaussian distribution parameters using momentum smoothing

        Parameters:
        -----------
        new_scores : np.ndarray
            New node scores
        momentum : float
            Momentum parameter, higher values mean more smoothing
        """
        if self.node_score_mu is None:
            self.node_score_mu = new_scores.mean()
            self.node_score_sigma = max(new_scores.std(), 1e-6)
        else:
            # Use momentum update
            new_mu = new_scores.mean()
            new_sigma = max(new_scores.std(), 1e-6)

            self.node_score_mu = momentum * self.node_score_mu + (1-momentum) * new_mu
            self.node_score_sigma = momentum * self.node_score_sigma + (1-momentum) * new_sigma


    def kmeans_anomaly_detection(self, raw_scores, node_embeddings, use_fixed_seed=True):
        """
        Use K-means clustering to analyze nodes in anomalous graphs

        Parameters:
        -----------
        raw_scores : torch.Tensor
            Node scores [num_nodes]
        node_embeddings : torch.Tensor  
            Node embeddings [num_nodes, embedding_dim]

        Returns:
        --------
        abnormal_indices : torch.Tensor
            Abnormal node indices
        normal_indices : torch.Tensor
            Normal node indices
        cluster_info : dict
            Clustering information
        """
        num_nodes = raw_scores.size(0)

        if num_nodes < self.kmeans_clusters:
            # Too few nodes, use TopK method directly
            return self._topk(raw_scores, "topk_small_graph")

        # Prepare K-means features: combine scores and embeddings
        scores_np = raw_scores.detach().cpu().numpy().reshape(-1, 1)
        embeddings_np = node_embeddings.detach().cpu().numpy()

        # Check for duplicate or identical data points
        # If all scores are the same, use TopK method
        if scores_np.max() - scores_np.min() < 1e-8:
            return self._topk(raw_scores, "topk_uniform_scores")

        # Normalize scores to [0,1] range
        scores_normalized = (scores_np - scores_np.min()) / (scores_np.max() - scores_np.min() + 1e-8)

        # Combine features: [scores, embeddings], give scores higher weight
        score_weight = 2.0
        features = np.concatenate([
            scores_normalized * score_weight,
            embeddings_np
        ], axis=1)

        # Check for duplicate feature vectors and data quality
        unique_features, unique_indices = np.unique(features, axis=0, return_inverse=True)
        n_unique = len(unique_features)

        # If we have fewer unique points than desired clusters, reduce cluster count
        effective_clusters = min(self.kmeans_clusters, n_unique)

        # Additional check: ensure sufficient data variation for clustering
        if effective_clusters < 2:
            # Fall back to TopK if we can't cluster effectively
            return self._topk(raw_scores, "topk_insufficient_unique")

        # Check if data has sufficient variance for clustering
        feature_variances = np.var(features, axis=0)
        if np.all(feature_variances < 1e-10):
            # All features are essentially constant, use TopK
            return self._topk(raw_scores, "topk_no_variance")

        if use_fixed_seed:
            random_state = 42
        else:
            random_state = None

        # K-means clustering with adjusted cluster count
        try:
            # Suppress sklearn convergence warnings for K-means
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                warnings.filterwarnings("ignore", message=".*Number of distinct clusters.*")

                kmeans = KMeans(n_clusters=effective_clusters, 
                       random_state=random_state, 
                       n_init=10,
                       max_iter=300)

                cluster_labels = kmeans.fit_predict(features)

            # Calculate average score for each cluster
            cluster_scores = []
            for i in range(effective_clusters):
                cluster_mask = cluster_labels == i
                if np.sum(cluster_mask) > 0:
                    avg_score = scores_np[cluster_mask].mean()
                    cluster_scores.append((i, avg_score, np.sum(cluster_mask)))
                else:
                    cluster_scores.append((i, 0.0, 0))

            # Sort clusters by average score
            cluster_scores.sort(key=lambda x: x[1], reverse=True)

            # Select abnormal nodes: prioritize nodes from high-score clusters
            if self.asm_selection_mode != "fixed_ratio":
                raise ValueError("Unsupported asm_selection_mode; use fixed_ratio or implement a validated confidence rule")
            target_abnormal_count = self._fallback_count(num_nodes)
            abnormal_indices = []
            normal_indices = []

            current_count = 0
            for cluster_id, avg_score, count in cluster_scores:
                cluster_nodes = np.where(cluster_labels == cluster_id)[0]

                if current_count < target_abnormal_count:
                    # Need more abnormal nodes
                    remaining_needed = target_abnormal_count - current_count
                    if count <= remaining_needed:
                        # Entire cluster as abnormal
                        abnormal_indices.extend(cluster_nodes)
                        current_count += count
                    else:
                        # Take only the highest-scoring part of this cluster
                        cluster_scores_detail = scores_np[cluster_nodes].flatten()
                        sorted_indices = cluster_nodes[np.argsort(cluster_scores_detail)[::-1]]
                        abnormal_indices.extend(sorted_indices[:remaining_needed])
                        normal_indices.extend(sorted_indices[remaining_needed:])
                        current_count = target_abnormal_count
                else:
                    # Remaining nodes are normal
                    normal_indices.extend(cluster_nodes)

            abnormal_indices = torch.tensor(abnormal_indices, device=raw_scores.device)
            normal_indices = torch.tensor(normal_indices, device=raw_scores.device)

            cluster_info = {
                "method": "kmeans",
                "clusters": effective_clusters,
                "cluster_scores": cluster_scores,
                "abnormal_count": len(abnormal_indices),
                "normal_count": len(normal_indices)
            }

            return abnormal_indices, normal_indices, cluster_info

        except Exception as e:
            # Fall back to TopK method
            return self._topk(raw_scores, "topk_fallback")

    def train(self, train_loader, lambda_f=0.5, margin=1.5, lambda_u=1.0,
              feature_mask_rate=0.1):
        """
        MIDL-based training with K-means anomaly detection
        """
        self.model.train()
        total_loss, total_lf, total_ls, total_lu = 0.0, 0.0, 0.0, 0.0
        all_node_scores = []

        for batch in train_loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            embeddings = self.model(batch)

            if self.node_score_mu is None:
                self.node_score_mu = 0.0
            if self.node_score_sigma is None:
                self.node_score_sigma = 1.0

            # Partition by explicit graph labels; batch ordering is irrelevant.
            graph_labels = batch.y.reshape(-1).to(self.device)
            if graph_labels.numel() != len(embeddings):
                raise ValueError("Graph labels and graph embeddings have different lengths")
            normal_mask = graph_labels == 0
            abnormal_mask = graph_labels == 1
            unlabeled_mask = graph_labels == -1
            if not normal_mask.any() or not abnormal_mask.any():
                logger.warning("Skipping batch without both normal and mixed graphs")
                continue
            emb_norm = [embeddings[i] for i in torch.where(normal_mask)[0].tolist()]
            emb_abn = [embeddings[i] for i in torch.where(abnormal_mask)[0].tolist()]

            # ==== 1. FEATURE CENTER ====
            all_nodes = [node for emb in emb_norm for node in emb]
            if len(all_nodes) == 0:
                continue
            C = torch.mean(torch.cat(all_nodes, dim=0), dim=0)  

            # ==== 2. LF-DR: Feature deviation + ranking ====
            devF_n = torch.stack([
                torch.norm(emb - C, dim=1).mean() for emb in emb_norm if emb.size(0) > 0
            ]).mean()

            devF_a = torch.stack([
                torch.norm(emb - C, dim=1).mean() for emb in emb_abn if emb.size(0) > 0
            ]).mean()

            lf_dr = devF_n + F.relu(margin - devF_a + devF_n)

            # ==== 3. LS-DR: Use K-means for score analysis ====
            score_norm, score_abn_top = [], []
            kmeans_info_list = []

            # Process normal graphs
            for emb in emb_norm:
                if emb.size(0) > 0:
                    raw_score = self.model.score_layer(emb).squeeze(-1)
                    score_norm.append(raw_score)
                    all_node_scores.append(raw_score.detach().cpu().numpy())

            # Process abnormal graphs - use K-means method
            for emb in emb_abn:
                if emb.size(0) > 0:
                    raw_score = self.model.score_layer(emb).squeeze(-1)

                    # Use K-means clustering analysis
                    abnormal_indices, normal_indices, cluster_info = self.kmeans_anomaly_detection(
                        raw_score, emb
                    )

                    kmeans_info_list.append(cluster_info)

                    # Scores of abnormal nodes
                    if len(abnormal_indices) > 0:
                        score_abn_top.append(raw_score[abnormal_indices])

                    # Add normal node scores to normal distribution
                    if len(normal_indices) > 0:
                        score_norm.append(raw_score[normal_indices])
                        all_node_scores.append(raw_score[normal_indices].detach().cpu().numpy())

            # devS(normal): Based on all normal nodes (including normal nodes in abnormal graphs)
            if len(score_norm) > 0:
                devS_n = torch.stack([
                    torch.norm((s - self.node_score_mu) / max(self.node_score_sigma, 1e-6), dim=0).mean()
                    for s in score_norm if s.numel() > 0
                ]).mean()
            else:
                devS_n = torch.tensor(0.0, device=self.device)

            # Ranking term: max normal score < mean abnormal score
            if len(score_norm) > 0 and len(score_abn_top) > 0:
                max_normal = torch.max(torch.cat(score_norm))
                mean_abnormal = torch.mean(torch.cat(score_abn_top))
                ls_dr = devS_n + F.relu(1 + max_normal - mean_abnormal)
            else:
                ls_dr = devS_n

            # ==== 4. Unlabeled consistency loss ====
            # Labels are intentionally not used here. The second view masks
            # node features only, preserving the graph topology.
            loss_u = torch.zeros((), device=self.device)
            if unlabeled_mask.any():
                aug_batch = batch.clone()
                if aug_batch.x is not None and feature_mask_rate > 0:
                    mask = torch.rand_like(aug_batch.x) < feature_mask_rate
                    aug_batch.x = aug_batch.x.masked_fill(mask, 0.0)
                aug_embeddings = self.model(aug_batch)
                consistency = []
                for idx in torch.where(unlabeled_mask)[0].tolist():
                    z1 = F.normalize(embeddings[idx].mean(dim=0), dim=0)
                    z2 = F.normalize(aug_embeddings[idx].mean(dim=0), dim=0)
                    consistency.append(F.mse_loss(z1, z2))
                if consistency:
                    loss_u = torch.stack(consistency).mean()

            # ==== 5. Total Loss ====
            total = ls_dr + lambda_f * lf_dr + lambda_u * loss_u
            total.backward()
            self.optimizer.step()

            # Accumulate
            total_loss += total.item()
            total_lf += lf_dr.item()
            total_ls += ls_dr.item()
            total_lu += loss_u.item()

        # Update Gaussian parameters
        if len(all_node_scores) > 0:
            all_node_scores = np.concatenate(all_node_scores)
            self.update_gaussian_params(all_node_scores, momentum=0.9)

        avg_total = total_loss / len(train_loader)
        avg_lf = total_lf / len(train_loader)
        avg_ls = total_ls / len(train_loader)
        avg_lu = total_lu / len(train_loader)

        #logger.debug(f"[Train] Total: {avg_total:.4f} | LF-DR: {avg_lf:.4f} | LS-DR: {avg_ls:.4f}")
        return avg_total, avg_lf, avg_ls, avg_lu

    def test(self, test_loader, vis_dir="outputs"):
        """
        Evaluate model on test set using score-level anomaly detection

        Returns:
        --------
        float: Average Precision score
        float: ROC-AUC score
        torch.Tensor: Graph-level scores
        torch.Tensor: Ground truth labels
        list: Raw node scores (per graph)
        list: Abnormal node indices (per graph, based on z-score)
        list: Abnormal graph indices
        dict: Abnormal graph index -> abnormal node indices in that graph
        """
        self.model.eval()
        graph_scores = []
        graph_labels = []
        raw_node_scores = []
        abnormal_nodes_list = []
        abnormal_graph_indices = []
        abnormal_graph_node_indices = {}
        graph_emb_list = []
        graph_label_list = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                batch = batch.to(self.device)
                embeddings = self.model(batch)
                all_nodes_emb = []
                all_graph_labels = []

                for i, emb in enumerate(embeddings):
                    if emb.size(0) == 0:
                        continue
                    graph_label = batch.y[i].item()
                    num_nodes = emb.size(0)
                    all_nodes_emb.append(emb.detach().cpu().numpy())
                    all_graph_labels.append(np.full(num_nodes, graph_label))
                    # Aggregate node embedding to graph embedding using mean/sum/max
                    graph_emb = emb.mean(dim=0).cpu().numpy()
                    graph_emb_list.append(graph_emb)
                    graph_label_list.append(batch.y[i].item())

                    # Step 1: Raw node scores from score layer, no Sigmoid
                    raw_scores = self.model.score_layer(emb).squeeze(-1)
                    raw_scores_np = raw_scores.detach().cpu().numpy()
                    raw_node_scores.append(raw_scores_np)

                    # Step 2: Graph-level score = average of top-k node scores
                    k = min(self.topk_nodes, raw_scores.size(0))
                    topk_scores = torch.topk(raw_scores, k=k).values
                    graph_score = topk_scores.mean().item()
                    graph_scores.append(graph_score)

                    # Step 3: Graph label
                    graph_labels.append(batch.y[i].item())

                    # Step 4: z-score for node-level candidate export.
                    if self.node_score_mu is not None and self.node_score_sigma is not None:
                        z_scores = (raw_scores_np - self.node_score_mu) / self.node_score_sigma
                        abnormal_nodes = np.where(z_scores > self.z_score_threshold)[0]
                        abnormal_nodes_list.append(abnormal_nodes.tolist())
                    else:
                        # No hard-coded test-time fraction: node candidates are
                        # unavailable until the training score reference exists.
                        abnormal_nodes_list.append([])

                # Collect all scores first, then determine abnormal graphs uniformly
                if len(graph_scores) > 0:
                    all_scores = np.array(graph_scores)
                    threshold = np.mean(all_scores)
                    for idx, score in enumerate(graph_scores):
                        if score > threshold:
                            abnormal_graph_indices.append(idx)
                            abnormal_graph_node_indices[idx] = abnormal_nodes_list[idx]

        # Step 6: Evaluation metrics (AP, AUC)
        if len(graph_scores) == 0:
            return 0.0, 0.0, torch.tensor([]), torch.tensor([]), [], [], [], {}

        scores_np = np.array(graph_scores)
        labels_np = np.array(graph_labels)

        ap = average_precision_score(labels_np, scores_np)

        try:
            roc_auc = roc_auc_score(labels_np, scores_np)
        except ValueError:
            # When only one class is present, ROC-AUC is undefined
            roc_auc = 0.5
            print("Warning: Only one class present in test set, ROC-AUC set to 0.5")

        return ap, roc_auc, torch.tensor(scores_np), torch.tensor(labels_np), raw_node_scores, abnormal_nodes_list, abnormal_graph_indices, abnormal_graph_node_indices

# Additional trainer classes

class MaxTrainer(MeanTrainer):
    """
    Trainer for one-class classification using Deep SVDD approach
    with max aggregation for graph embeddings
    """
    def train(self, train_loader):
        """Training with max pooling instead of mean pooling"""
        self.model.train()
        total_loss = 0
        svdd_losses = []
        reg_losses = []

        # Process each batch
        for batch in train_loader:
            # Move batch to device
            batch = batch.to(self.device)

            # Reset gradients
            self.optimizer.zero_grad()

            # Forward pass through the model
            embeddings = self.model(batch)

            # Compute max embeddings for each graph
            max_embeddings = []
            for emb in embeddings:
                if emb.size(0) > 0:
                    max_emb = torch.max(emb, dim=0)[0]
                    max_embeddings.append(max_emb)

            if len(max_embeddings) == 0:
                continue

            max_embeddings = torch.stack(max_embeddings)

            # First epoch: compute center as mean of all embeddings
            if self.center is None:
                with torch.no_grad():
                    self.center = torch.mean(max_embeddings, dim=0)

            # Compute SVDD loss (distance to center)
            svdd_loss = torch.mean(torch.sum((max_embeddings - self.center) ** 2, dim=1))

            # Compute regularization loss if beta > 0
            if self.beta > 0:
                if self.regularizer == "variance":
                    # Variance regularization
                    variance = torch.mean(torch.var(max_embeddings, dim=0))
                    reg_loss = -variance
                else:
                    # L2 regularization
                    reg_loss = torch.mean(torch.sum(max_embeddings ** 2, dim=1))

                # Total loss
                loss = self.alpha * svdd_loss + self.beta * reg_loss
                reg_losses.append(reg_loss.item())
            else:
                # No regularization
                loss = svdd_loss

            # Backward pass and optimization
            loss.backward()
            self.optimizer.step()

            # Record losses
            total_loss += loss.item()
            svdd_losses.append(svdd_loss.item())

        # Calculate average losses
        avg_loss = total_loss / len(train_loader)
        avg_svdd_loss = np.mean(svdd_losses)

        return avg_svdd_loss


class SumTrainer(MeanTrainer):
    """
    Trainer for one-class classification using Deep SVDD approach
    with sum aggregation for graph embeddings
    """
    def train(self, train_loader):
        """Training with sum pooling instead of mean pooling"""
        self.model.train()
        total_loss = 0
        svdd_losses = []
        reg_losses = []

        # Process each batch
        for batch in train_loader:
            # Move batch to device
            batch = batch.to(self.device)

            # Reset gradients
            self.optimizer.zero_grad()

            # Forward pass through the model
            embeddings = self.model(batch)

            # Compute sum embeddings for each graph
            sum_embeddings = []
            for emb in embeddings:
                if emb.size(0) > 0:
                    sum_emb = torch.sum(emb, dim=0)
                    sum_embeddings.append(sum_emb)

            if len(sum_embeddings) == 0:
                continue

            sum_embeddings = torch.stack(sum_embeddings)

            # First epoch: compute center as mean of all embeddings
            if self.center is None:
                with torch.no_grad():
                    self.center = torch.mean(sum_embeddings, dim=0)

            # Compute SVDD loss (distance to center)
            svdd_loss = torch.mean(torch.sum((sum_embeddings - self.center) ** 2, dim=1))

            # Compute regularization loss if beta > 0
            if self.beta > 0:
                if self.regularizer == "variance":
                    # Variance regularization
                    variance = torch.mean(torch.var(sum_embeddings, dim=0))
                    reg_loss = -variance
                else:
                    # L2 regularization
                    reg_loss = torch.mean(torch.sum(sum_embeddings ** 2, dim=1))

                # Total loss
                loss = self.alpha * svdd_loss + self.beta * reg_loss
                reg_losses.append(reg_loss.item())
            else:
                # No regularization
                loss = svdd_loss

            # Backward pass and optimization
            loss.backward()
            self.optimizer.step()

            # Record losses
            total_loss += loss.item()
            svdd_losses.append(svdd_loss.item())

        # Calculate average losses
        avg_loss = total_loss / len(train_loader)
        avg_svdd_loss = np.mean(svdd_losses)

        return avg_svdd_loss


def get_trainer(aggregation, model, optimizer, alpha, beta, device, **kwargs):
    """
    Factory function to get the appropriate trainer based on aggregation type

    Parameters:
    -----------
    aggregation : str
        Type of aggregation ('Mean', 'Max', or 'Sum')
    model : torch.nn.Module
        GNN model
    optimizer : torch.optim.Optimizer
        Optimizer for model parameters
    alpha : float
        Weight for SVDD loss
    beta : float
        Weight for regularization loss
    device : torch.device
        Device to run training on
    **kwargs : dict
        Additional parameters for MeanTrainer (z_score_threshold, topk_nodes, etc.)

    Returns:
    --------
    BaseTrainer
        Trainer instance
    """
    if aggregation == "Mean":
        return MeanTrainer(
            model=model,
            optimizer=optimizer,
            alpha=alpha,
            beta=beta,
            device=device,
            **kwargs
        )
    elif aggregation == "Max":
        return MaxTrainer(
            model=model,
            optimizer=optimizer,
            alpha=alpha,
            beta=beta,
            device=device
        )
    elif aggregation == "Sum":
        return SumTrainer(
            model=model,
            optimizer=optimizer,
            alpha=alpha,
            beta=beta,
            device=device
        )
    else:
        raise ValueError(f"Unknown aggregation type: {aggregation}")
