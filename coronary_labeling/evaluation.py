"""Metrics for point labeling and for nnU-Net segmentation."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from .segments import SEGMENT_NAMES


def segment_report(truth, predicted, names=SEGMENT_NAMES):
    """Precision, recall and F1 per class, as a text table.

    ``names`` maps class ids to display names; pass ``{}`` for plain numbers.
    """
    classes = sorted(set(np.unique(truth)) | set(np.unique(predicted)))
    titles = [f"{c} {names.get(c, '')}".strip() for c in classes]
    return classification_report(
        truth, predicted, labels=classes, target_names=titles, zero_division=0
    )


def nnunet_dice_table(summary_paths):
    """Mean Dice per segment and fold from nnU-Net ``summary.json`` files.

    Segments without reference voxels are NaN. The ``mean`` column averages folds.
    """
    folds = {}
    for fold, path in enumerate(summary_paths):
        with open(path) as file:
            means = json.load(file)["mean"]
        folds[f"fold_{fold}"] = {int(k): v["Dice"] for k, v in means.items()}
    table = pd.DataFrame(folds).sort_index()
    table["mean"] = table.mean(axis=1)
    return table
