"""Create the NB05 expression labels from the NB02 corrected log-TPM matrix."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore, zscore

from ._tables import LABEL_COLUMNS, read_splits, write_tsv


def prepare_labels(splits, expression_path):
    genes = pd.Index(splits["gene_id"].unique())
    donors = pd.Index(splits["donor_id"].unique())
    if len(splits) != len(genes) * len(donors):
        raise ValueError("Expected one split assignment for every gene–donor combination.")

    expression = pd.read_csv(
        expression_path, usecols=["TargetID", *donors], dtype={"TargetID": str},
    ).set_index("TargetID", verify_integrity=True)
    values = expression.loc[genes, donors].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(values).all() or (np.ptp(values, axis=1) == 0).any():
        raise ValueError("Each gene must have finite, nonconstant expression across donors.")

    # NB05 casts corrected expression to float32 before deriving Z and P.
    standardized = np.stack([zscore(row, ddof=0, nan_policy="raise") for row in values])
    percentiles = np.stack([
        percentileofscore(row, row, kind="rank", nan_policy="raise")
        for row in values
    ])
    positions = (genes.get_indexer(splits["gene_id"]), donors.get_indexer(splits["donor_id"]))
    return splits.assign(
        Y=values[positions], Z=standardized[positions], P=percentiles[positions],
    )[LABEL_COLUMNS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--expression", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    labels = prepare_labels(read_splits(args.splits), args.expression)
    write_tsv(labels, args.output)
    print(f"Wrote {len(labels):,} label records to {args.output}")


if __name__ == "__main__":
    main()
