import json

import numpy as np
import pandas as pd
import pytest

from coronary_labeling.evaluation import nnunet_dice_table
from coronary_labeling.features import (
    GRAPH_FEATURES,
    add_graph_features,
    add_transition_labels,
    feature_columns,
    load_cases,
    shuffle_rows,
)
from coronary_labeling.models import MODEL_FACTORIES, split_by_case, train_and_predict
from coronary_labeling.synthetic import synthetic_centerline


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tables")
    for number in range(1, 5):
        for offset, condition in enumerate("nd"):
            tree = synthetic_centerline("rca", jitter=1.0, seed=10 * offset + number)
            tree.to_csv(folder / f"df_rca_{condition}{number}.csv", index=False)
    return load_cases(folder, "rca")


def test_cases_never_cross_the_split(cases):
    train, test = split_by_case(cases)
    keys = [set(map(tuple, part[["case", "condition"]].to_numpy())) for part in (train, test)]
    assert not keys[0] & keys[1]
    assert len(keys[0] | keys[1]) == 8


def test_node_index_follows_the_label_order(cases):
    """Documents why the node index is flagged as label-dependent."""
    data = add_graph_features(cases)
    for _, case in data.groupby(["case", "condition"]):
        assert case.sort_values("node")["label"].is_monotonic_increasing
    assert "node" not in feature_columns("graph", include_node_index=False)


def test_shuffling_breaks_the_link_between_node_index_and_label(cases):
    shuffled = shuffle_rows(cases)
    assert shuffled["case"].drop_duplicates().tolist() == cases["case"].drop_duplicates().tolist()
    data = add_graph_features(shuffled)
    for _, case in data.groupby(["case", "condition"]):
        assert not case.sort_values("node")["label"].is_monotonic_increasing


def test_cases_load_in_numeric_order(tmp_path):
    for name in ("n10", "n2", "d1"):
        synthetic_centerline("rca").to_csv(tmp_path / f"df_rca_{name}.csv", index=False)
    order = load_cases(tmp_path, "rca")[["condition", "case"]].drop_duplicates()
    assert order.to_numpy().tolist() == [["Normal", 2], ["Normal", 10], ["Diseased", 1]]


@pytest.mark.parametrize("name", MODEL_FACTORIES)
def test_every_classifier_runs(cases, name):
    train, test = split_by_case(add_graph_features(cases))
    result = train_and_predict(name, train, test, GRAPH_FEATURES)
    assert len(result.predictions) == len(test)
    assert 0 <= result.accuracy <= 1


def test_transition_labels_skip_the_first_change():
    table = pd.DataFrame({"label": [1, 1, 2, 3, 3, 4], "case": 1, "condition": "Normal"})
    assert add_transition_labels(table)["label_change"].tolist() == [0, 0, 0, 1, 0, 2]


def test_graphsage_trains(cases):
    pytest.importorskip("torch_geometric")
    from coronary_labeling.gnn import case_to_graph, train_graphsage

    label_map = {s: i for i, s in enumerate(sorted(cases["label"].unique()))}
    graphs = [case_to_graph(c, label_map) for _, c in cases.groupby(["case", "condition"])]
    _, history = train_graphsage(graphs[:6], graphs[6:], len(label_map), epochs=20)
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_dice_table(tmp_path):
    paths = []
    for fold, dice in enumerate((0.8, 0.6)):
        path = tmp_path / f"{fold}.json"
        path.write_text(json.dumps({"mean": {"1": {"Dice": dice}, "15": {"Dice": float("nan")}}}))
        paths.append(path)
    table = nnunet_dice_table(paths)
    assert table.loc[1, "mean"] == pytest.approx(0.7)
    assert np.isnan(table.loc[15, "mean"])
