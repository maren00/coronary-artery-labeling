"""Train and compare the classical models on centerline tables."""

import argparse

import _path  # noqa: F401
from coronary_labeling.evaluation import segment_report
from coronary_labeling.features import (
    add_graph_features,
    add_transition_labels,
    feature_columns,
    load_cases,
    transition_graph_features,
)
from coronary_labeling.models import MODEL_FACTORIES, split_by_case, train_and_predict
from coronary_labeling.segments import SEGMENT_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", help="folder written by prepare_centerlines.py")
    parser.add_argument("--artery", choices=["rca", "lca"], required=True)
    parser.add_argument("--features", choices=["coordinates", "graph"], default="graph")
    parser.add_argument("--task", choices=["segments", "transitions"], default="segments")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_FACTORIES),
                        default=list(MODEL_FACTORIES), metavar="MODEL")
    parser.add_argument("--drop-node-index", action="store_true",
                        help="leave out the feature that follows the row order")
    args = parser.parse_args()

    data = load_cases(args.tables, args.artery)
    target, kind = "label", args.features
    if args.task == "transitions":
        data = add_graph_features(add_transition_labels(data), transition_graph_features)
        target, kind = "label_change", "graph"
    elif kind == "graph":
        data = add_graph_features(data)
    columns = feature_columns(kind, include_node_index=not args.drop_node_index)

    train, test = split_by_case(data)
    results = {
        name: train_and_predict(name, train, test, columns, target) for name in args.models
    }
    for name, result in sorted(results.items(), key=lambda item: -item[1].accuracy):
        print(f"{name:22s} {result.accuracy:.4f}")
    best = max(results, key=lambda name: results[name].accuracy)
    predictions = results[best].predictions
    names = {} if args.task == "transitions" else SEGMENT_NAMES
    print(f"\n{best}")
    print(segment_report(predictions[target], predictions["prediction"], names))


if __name__ == "__main__":
    main()
