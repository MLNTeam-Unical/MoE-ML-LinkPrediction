import torch
import torch.nn as nn
import pandas as pd
from collections import defaultdict


class MixtureOfExperts(nn.Module):
    def __init__(
        self,
        input_size,
        experts_path,
        expert_names,
        dataset,
        fold=1,
        num_hidden_layers=2,
        hidden_size=16,
        dropout=0.3,
        initial_margin=0.3,
        max_margin=0.5,
        margin_increase_rate=1e5,
    ):
        super().__init__()
        self.experts_path = experts_path
        self.expert_names = expert_names
        self.dataset = dataset
        self.fold = fold
        self.num_experts = len(expert_names)
        self.input_size = input_size
        self.dropout = dropout
        self.initial_margin = initial_margin
        self.max_margin = max_margin
        self.margin_increase_rate = margin_increase_rate
        self.epoch = 0

        self.gater = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            *[
                nn.Sequential(
                    nn.Linear(hidden_size, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for _ in range(num_hidden_layers - 1)
            ],
            nn.Linear(hidden_size, self.num_experts),
        )

        self.expert_preds = {expert: defaultdict(lambda: defaultdict(dict)) for expert in self.expert_names}
        self.attention_weights = None
        self.load_expert_predictions()

    def load_expert_predictions(self):
        for expert in self.expert_names:
            expert_prediction_file = f"{self.experts_path}/{expert}/{self.dataset}/scores_fold{self.fold}.csv"
            data = pd.read_csv(expert_prediction_file, sep=r"\s+")

            # Normalize scores in [0, 1]
            score_min = data["score"].min()
            score_max = data["score"].max()
            if score_max != score_min:
                data["score"] = (data["score"] - score_min) / (score_max - score_min)
            else:
                data["score"] = 0.5

            grouped = data.groupby("layer")
            for layer, group in grouped:
                self.expert_preds[expert][int(layer)] = dict(zip(zip(group["src"], group["dst"]), group["score"]))

    def forward(self, input_features, is_training=True):
        x = input_features[:, : self.input_size]
        logits = self.gater(x)
        self.attention_weights = nn.Softmax(dim=1)(logits)

        edges = input_features[:, self.input_size :].tolist()
        # Some experts may not ship full predictions in the "clean" sample repo.
        # For missing (u, v, layer) scores, fall back to a neutral 0.5 value.
        batch_experts_predictions = []
        for edge in edges:
            u, v, layer = int(edge[0]), int(edge[1]), int(edge[2])
            layer_dicts = [self.expert_preds[name][layer] for name in self.expert_names]
            preds = [d.get((u, v), d.get((v, u), 0.5)) for d in layer_dicts]
            batch_experts_predictions.append(preds)

        batch_experts_predictions = torch.tensor(
            batch_experts_predictions,
            dtype=input_features.dtype,
            device=input_features.device,
        )

        weighted_preds = torch.sigmoid(torch.sum(self.attention_weights * batch_experts_predictions, dim=1))
        return weighted_preds, self.attention_weights

    def get_expert_weights(self):
        if self.attention_weights is None:
            raise ValueError("Attention weights not computed. Call forward() first.")
        attention_weights_tensor = self.attention_weights.mean(dim=0)
        return {
            expert: round(weight.item(), 5)
            for expert, weight in zip(self.expert_names, attention_weights_tensor)
        }

    def compute_loss(self, predictions, labels):
        loss_fn = nn.BCELoss()
        return loss_fn(predictions, labels)

    def increment_epoch(self):
        self.epoch += 1

