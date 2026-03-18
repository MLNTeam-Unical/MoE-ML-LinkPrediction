import json
import os
from datetime import datetime


def write_results(path_out, avg_scores, std_scores, parameters):
    os.makedirs(path_out, exist_ok=True)

    print("------------------- Average (across folds) Evaluation Scores -------------------")
    print(
        f"AUC = {avg_scores['auc']:.4f} \\pm {std_scores['auc']:.2f}, "
        f"AP = {avg_scores['ap']:.4f} \\pm {std_scores['ap']:.2f}, "
        f"MRR = {avg_scores['mrr']:.2f} \\pm {std_scores['mrr']:.2f}, "
        f"Hits@1 = {avg_scores['hits@1']:.2f} \\pm {std_scores['hits@1']:.2f}, "
        f"Hits@5 = {avg_scores['hits@5']:.2f} \\pm {std_scores['hits@5']:.2f}, "
        f"Hits@10 = {avg_scores['hits@10']:.2f} \\pm {std_scores['hits@10']:.2f}, "
        f"Hits@50 = {avg_scores['hits@50']:.2f} \\pm {std_scores['hits@50']:.2f}, "
        f"Hits@100 = {avg_scores['hits@100']:.2f} \\pm {std_scores['hits@100']:.2f}"
    )

    print("\n------------------- Average Attention Scores -------------------")
    for expert, score in avg_scores["attention_scores"].items():
        std = std_scores["attention_scores"][expert]
        print(f"  {expert}: {score:.5f} \\pm {std:.5f}")

    file_name = os.path.join(path_out, "results.json")
    try:
        with open(file_name, "r") as file:
            data = json.load(file)
    except FileNotFoundError:
        data = []

    existing_index = None
    for i, experiment in enumerate(data):
        if experiment.get("parameters") == parameters:
            existing_index = i
            break

    experiment_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "parameters": parameters,
        "mean_results": avg_scores,
        "std_results": std_scores,
    }

    if existing_index is not None:
        data[existing_index] = experiment_data
    else:
        data.append(experiment_data)

    with open(file_name, "w") as file:
        json.dump(data, file, indent=4)

