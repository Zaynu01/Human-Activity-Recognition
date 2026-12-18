"""Evaluation helpers for saved predictions and confusion counts."""

import numpy as np
import pandas as pd


def scores_from_counts(counts):
    # Rows are true activities. Columns are predicted activities.
    counts = np.asarray(counts)
    correct = counts.diagonal()
    possible = counts.sum(axis=1) + counts.sum(axis=0)
    f1 = np.divide(2 * correct, possible, out=np.zeros(len(correct)), where=possible > 0)
    return correct.sum() / counts.sum(), f1


def recall_from_counts(counts):
    counts = np.asarray(counts)
    return counts.diagonal() / counts.sum(axis=1)


def group_confusion(counts, group_label):
    # Merge food rows and columns to apply the 18-to-15 label map.
    size = len(np.unique(group_label))
    grouped = np.zeros((size, size), dtype=int)
    np.add.at(grouped, (group_label[:, None], group_label[None, :]), counts)
    return grouped


def results_by_seed(matrices, seeds):
    records = []
    for seed, counts in zip(seeds, matrices):
        accuracy, f1 = scores_from_counts(counts)
        records.append({"Seed": seed, "Accuracy": accuracy, "Macro F1": f1.mean()})
    return pd.DataFrame(records).set_index("Seed")


def read_matched_predictions(path, manifest, *, label_column="original_label"):
    predictions = pd.read_csv(path).set_index("window_id")
    if not predictions.index.is_unique or set(predictions.index) != set(manifest.index):
        raise ValueError(f"Window IDs differ: {path}")
    matched = predictions.reindex(manifest.index)
    if (not matched[label_column].equals(manifest["original_label"])
            or not matched["participant_id"].equals(manifest["participant_id"])):
        raise ValueError(f"Labels or participants differ: {path}")
    return matched

