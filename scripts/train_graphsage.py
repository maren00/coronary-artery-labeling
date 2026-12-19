"""Train GraphSAGE on centerline tables with an 80/20 split by tree."""

import argparse

import _path  # noqa: F401
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from coronary_labeling.evaluation import segment_report
from coronary_labeling.features import CASE_KEYS, load_cases
from coronary_labeling.gnn import case_to_graph, evaluate, train_graphsage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", help="folder written by prepare_centerlines.py")
    parser.add_argument("--artery", choices=["rca", "lca"], required=True)
    parser.add_argument("--epochs", type=int, default=600)
    args = parser.parse_args()

    data = load_cases(args.tables, args.artery)
    segments = np.array(sorted(data["label"].unique()))
    label_map = {segment: index for index, segment in enumerate(segments)}
    graphs = [case_to_graph(case, label_map) for _, case in data.groupby(CASE_KEYS)]
    train, test = train_test_split(graphs, test_size=0.2, random_state=42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = train_graphsage(train, test, len(segments), args.epochs, device=device)
    _, accuracy, truth, predicted = evaluate(model, test, device)
    print(f"Test accuracy after {args.epochs} epochs: {accuracy:.4f}")
    print(segment_report(segments[truth], segments[predicted]))


if __name__ == "__main__":
    main()
