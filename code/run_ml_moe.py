import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import networkx as nx
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset, Sampler

import evaluation
import util
from lp_heuristics import get_heuristics
from ml_moe_beta import MixtureOfExperts


seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Mixture of Experts model for Link Prediction in Multilayer Networks."
    )
    parser.add_argument("--dataset", type=str, required=True, help="Name of the dataset")
    parser.add_argument("--num_epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate for training")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 regularization factor")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout for gating MLP")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training")
    parser.add_argument("--hidden_size", type=int, default=16, help="Hidden size for gating MLP")
    parser.add_argument("--num_hidden_layers", type=int, default=2, help="Number of hidden layers in gating MLP")
    parser.add_argument("--experts_path", type=str, required=True, help="Path to expert predictions directory")
    parser.add_argument("--num_folds", type=int, default=10, help="Number of folds for cross-validation")
    parser.add_argument("--expert_names", type=str, nargs="+", required=True, help="Expert model names")
    parser.add_argument("--heuristic_names", type=str, nargs="+", required=True, help="Heuristic feature names")
    parser.add_argument("--alpha", type=float, default=0.5, help="Alpha for multilayer heuristics")
    return parser.parse_args()


class BalancedBatchSampler(Sampler):
    def __init__(self, labels, batch_size, drop_last=False):
        self.labels = labels
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.positive_indices = np.where(labels == 1)[0]
        self.negative_indices = np.where(labels == 0)[0]

        self.pos_length = len(self.positive_indices)
        self.neg_length = len(self.negative_indices)
        self.length = min(self.pos_length, self.neg_length) * 2

        self.num_batches = self.length // self.batch_size
        if not self.drop_last and self.length % self.batch_size != 0:
            self.num_batches += 1

    def __iter__(self):
        pos_indices = self.positive_indices.copy()
        neg_indices = self.negative_indices.copy()
        np.random.shuffle(pos_indices)
        np.random.shuffle(neg_indices)

        for _ in range(self.num_batches):
            batch_size = min(self.batch_size, len(pos_indices), len(neg_indices))
            pos_batch = pos_indices[:batch_size]
            neg_batch = neg_indices[:batch_size]

            batch = np.concatenate([pos_batch, neg_batch])
            np.random.shuffle(batch)
            yield batch

            pos_indices = pos_indices[batch_size:]
            neg_indices = neg_indices[batch_size:]

            if len(pos_indices) < batch_size:
                pos_indices = self.positive_indices.copy()
                np.random.shuffle(pos_indices)
            if len(neg_indices) < batch_size:
                neg_indices = self.negative_indices.copy()
                np.random.shuffle(neg_indices)

    def __len__(self):
        return self.num_batches


def load_data(dataset, fold, heuristic_names, args):
    # Use one expert file as the canonical edge list + splits/labels.
    # In the clean sample repo, some expert files may be truncated; prefer an expert
    # that contains both positive and negative labels.
    df = None
    for candidate in args.expert_names:
        path_fold = os.path.join(
            os.getcwd(), args.experts_path, candidate, dataset, f"scores_fold{fold}.csv"
        )
        if not os.path.exists(path_fold):
            continue
        candidate_df = pd.read_csv(path_fold, sep=r"\s+")
        uniq = set(candidate_df["true_edge"].unique().tolist())
        if 0 in uniq and 1 in uniq:
            df = candidate_df
            break
        if df is None:
            df = candidate_df

    if df is None:
        raise FileNotFoundError(
            f"No expert predictions found under {args.experts_path} for dataset={dataset}, fold={fold}"
        )

    # Build per-layer training graphs directly from the fold split.
    # Heuristics treat layers as 1-based indices.
    num_layers = int(df["layer"].max())
    layer_graphs = [nx.Graph() for _ in range(num_layers)]
    train_pos = df[(df["train"] == 1) & (df["true_edge"] == 1)]
    for l, group in train_pos.groupby("layer"):
        g = layer_graphs[int(l) - 1]
        g.add_edges_from(zip(group["src"].tolist(), group["dst"].tolist()))

    heuristic_file_path = os.path.join(
        os.getcwd(),
        "data",
        "prep_nets",
        dataset,
        "heuristics_balanced",
        f"heuristics_fold{fold}_alpha{args.alpha}.csv",
    )

    if os.path.exists(heuristic_file_path):
        heuristic_df = pd.read_csv(heuristic_file_path, sep=r"\s+")
        missing_heuristics = [h for h in heuristic_names if h not in heuristic_df.columns]
        if missing_heuristics:
            edges = df[["src", "dst", "layer"]].values.tolist()
            computed_features = get_heuristics(layer_graphs, edges, missing_heuristics, args.alpha)
            for i, h in enumerate(missing_heuristics):
                heuristic_df[h] = np.round(computed_features[i], 5)
            heuristic_df.to_csv(heuristic_file_path, sep=" ", index=False, float_format="%.5f")
    else:
        start_time = time.time()
        edges = df[["src", "dst", "layer"]].values.tolist()
        computed_features = get_heuristics(layer_graphs, edges, heuristic_names, args.alpha)
        print(f"Heuristics computed in {time.time() - start_time:.3f}s")

        heuristic_df = pd.DataFrame(
            {
                "src": df["src"],
                "dst": df["dst"],
                "layer": df["layer"],
                "true_edge": df["true_edge"],
                "train": df["train"],
                "test": df["test"],
                "val": df["val"],
                **{h: np.round(computed_features[i], 5) for i, h in enumerate(heuristic_names)},
            }
        )
        os.makedirs(os.path.dirname(heuristic_file_path), exist_ok=True)
        heuristic_df.to_csv(heuristic_file_path, sep=" ", index=False, float_format="%.5f")

    df = pd.merge(df, heuristic_df[["src", "dst", "layer"] + heuristic_names], on=["src", "dst", "layer"])

    training_data = df[df["train"] == 1]
    validation_data = df[df["val"] == 1]
    test_data = df[df["test"] == 1]

    def to_tensors(data):
        features = [data[h].tolist() for h in heuristic_names]
        srcs = data["src"].tolist()
        dsts = data["dst"].tolist()
        layers = data["layer"].tolist()
        features.extend([srcs, dsts, layers])

        labels = data["true_edge"].tolist()
        features_tensor = torch.tensor(features, dtype=torch.float32).permute(1, 0)
        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        return features_tensor, labels_tensor

    return layer_graphs, to_tensors(training_data), to_tensors(validation_data), to_tensors(test_data)


def train_model(args, training_set, validation_set, fold_id):
    train_x, train_y = training_set
    val_x, val_y = validation_set

    batch_size = args.batch_size
    train_sampler = BalancedBatchSampler(train_y.numpy(), batch_size=batch_size)
    val_sampler = BalancedBatchSampler(val_y.numpy(), batch_size=batch_size)

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_sampler=train_sampler)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_sampler=val_sampler)

    model = MixtureOfExperts(
        input_size=len(args.heuristic_names),
        expert_names=args.expert_names,
        experts_path=args.experts_path,
        dataset=args.dataset,
        num_hidden_layers=args.num_hidden_layers,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        fold=fold_id,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0

    for _epoch in range(args.num_epochs):
        model.train()
        train_loss = 0.0

        for batch_features, batch_labels in train_loader:
            optimizer.zero_grad()
            batch_predictions, _ = model(batch_features, is_training=True)
            loss = model.compute_loss(batch_predictions, batch_labels)
            train_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            model.increment_epoch()

        train_loss /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_predictions, _ = model(batch_features, is_training=False)
                val_loss += model.compute_loss(batch_predictions, batch_labels).item()
        val_loss /= max(1, len(val_loader))

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return model


def evaluate_model(trained_model, test_set):
    features_tensor, labels_tensor = test_set
    test_ds = TensorDataset(features_tensor, labels_tensor)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)

    trained_model.eval()
    with torch.no_grad():
        for test_features, test_labels in test_loader:
            test_predictions, _ = trained_model(test_features, is_training=False)
            attn = trained_model.get_expert_weights()

            test_predictions = test_predictions.cpu().numpy()
            test_labels = test_labels.cpu().numpy()

            pos_scores = test_predictions[test_labels == 1].tolist()
            neg_scores = test_predictions[test_labels == 0].tolist()

            scores = evaluation.compute_score(pos_scores, neg_scores)
            return {
                "auc": scores["auc"],
                "ap": scores["ap"],
                "mrr": evaluation.evaluate_mrr(pos_scores, neg_scores),
                "hits@1": evaluation.compute_hits_at_k(pos_scores, neg_scores, 1),
                "hits@5": evaluation.compute_hits_at_k(pos_scores, neg_scores, 5),
                "hits@10": evaluation.compute_hits_at_k(pos_scores, neg_scores, 10),
                "hits@50": evaluation.compute_hits_at_k(pos_scores, neg_scores, 50),
                "hits@100": evaluation.compute_hits_at_k(pos_scores, neg_scores, 100),
                "attention_scores": attn,
            }


def average_scores(list_of_dicts):
    keys = ["auc", "ap", "mrr", "hits@1", "hits@5", "hits@10", "hits@50", "hits@100"]
    avg = {k: float(np.mean([d[k] for d in list_of_dicts])) for k in keys}
    std = {k: float(np.std([d[k] for d in list_of_dicts])) for k in keys}

    # attention_scores: per-expert mean/std
    expert_names = list(list_of_dicts[0]["attention_scores"].keys())
    avg_att = {}
    std_att = {}
    for e in expert_names:
        values = [d["attention_scores"][e] for d in list_of_dicts]
        avg_att[e] = round(float(np.mean(values)), 5)
        std_att[e] = round(float(np.std(values)), 5)
    avg["attention_scores"] = avg_att
    std["attention_scores"] = std_att
    return avg, std


if __name__ == "__main__":
    args = parse_args()

    args.heuristic_names = sorted(args.heuristic_names)

    evaluation_scores = []
    for fold_id in range(1, args.num_folds + 1):
        start_time = time.time()
        _layer_graphs, training_set, validation_set, test_set = load_data(
            args.dataset, fold_id, args.heuristic_names, args
        )
        trained_model = train_model(args, training_set, validation_set, fold_id)
        evaluation_scores.append(evaluate_model(trained_model, test_set))
        print(f"Fold {fold_id} done in {time.time() - start_time:.2f}s")

    avg_scores, std_scores = average_scores(evaluation_scores)

    path_out = os.path.join(os.getcwd(), "outputs", args.dataset)
    util.write_results(path_out + "/", avg_scores, std_scores, vars(args))

