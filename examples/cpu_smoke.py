"""Exercise the expression labels, Ridge, and matching controls on synthetic data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data_preparation.prepare_labels import prepare_labels
from expression.matching_control import matching_metrics
from expression.ridge import fit_ridge
from expression.validation import nb15_pearson
from motif_transfer.prepare import known_feature_controls


def shared_feature_score(dosages, train):
    features = pd.DataFrame({
        "gene_id": np.where(train, "seen", "unseen"),
        "split": np.where(train, "train", "unseen_test"),
        "motif_delta": dosages - 1.0,
    })
    features["target_shared"] = features["motif_delta"] / 2.0
    features["target_locus_specific"] = features["target_shared"] * np.where(train, 1, -1)
    controls = known_feature_controls(features)
    return controls.loc[controls["world"].eq("shared"), "mean_pearson_score"].item()


def main():
    dosages = np.tile([0.0, 1.0, 2.0], 6)
    donors = [f"donor-{index:02d}" for index in range(len(dosages))]
    train = np.arange(len(dosages)) < 12
    splits = pd.DataFrame({
        "gene_id": "example-gene", "donor_id": donors, "group": "random_split",
        "split": np.where(train, "train", "val"),
    })
    with TemporaryDirectory() as directory:
        path = Path(directory) / "expression.csv"
        expression = pd.DataFrame([4.0 + dosages], columns=donors)
        expression.insert(0, "TargetID", "example-gene")
        expression.to_csv(path, index=False)
        labels = prepare_labels(splits, path)

    y = labels["Z"].to_numpy(dtype=float)
    x = dosages[:, None]
    prediction, _, _ = fit_ridge(x[train], y[train], x[~train])
    _, ridge_score = nb15_pearson(y[~train], prediction)
    matching_gain = matching_metrics(y[~train], prediction, ["A"] * 3 + ["B"] * 3)["matching_gain"]
    motif_score = shared_feature_score(dosages, train)
    np.testing.assert_allclose([ridge_score, matching_gain, motif_score], [1, 1, 1], atol=1e-8)
    print("Synthetic CPU smoke check")
    print(f"Ridge validation Pearson r     {ridge_score:.6f}")
    print(f"Matched-donor Pearson gain    {matching_gain:.6f}")
    print(f"Shared-feature unseen Pearson {motif_score:.6f}")


if __name__ == "__main__":
    main()
