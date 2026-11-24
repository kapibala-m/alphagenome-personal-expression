"""Select the original Full400 train and validation records from the NB08 manifest."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation._tables import LABEL_COLUMNS, LABEL_DTYPES, SPLIT_COLUMNS, _read_records, write_tsv


SEEN_GROUPS = ("random_split", "yri_split")
SEEN_SPLITS = ("train", "val")
UNSEEN_GENES = 670
UNSEEN_DONORS = 421
MANIFEST_COLUMNS = [*LABEL_COLUMNS, "sequence_file", "sequence_row"]
MANIFEST_DTYPES = {
    **dict.fromkeys([*SPLIT_COLUMNS, "sequence_file"], str),
    **LABEL_DTYPES,
    "sequence_row": np.int64,
}


def read_manifest(path):
    records = _read_records(path, MANIFEST_COLUMNS, MANIFEST_DTYPES)
    if (records["sequence_row"] < 0).any():
        raise ValueError("HDF5 sequence rows must be zero-based nonnegative integers.")
    if not np.isfinite(records[list(LABEL_DTYPES)].to_numpy()).all():
        raise ValueError("The expression manifest has nonfinite labels.")
    return records


def validate_full400(records):
    if set(records["split"]) != set(SEEN_SPLITS):
        raise ValueError("Full400 requires train and validation records only.")
    genes = records[["group", "gene_id"]].drop_duplicates()
    if genes["group"].value_counts().to_dict() != dict.fromkeys(SEEN_GROUPS, 200):
        raise ValueError("Full400 requires 200 Random and 200 Population genes.")
    if not genes["gene_id"].is_unique:
        raise ValueError("Full400 gene groups must be disjoint.")
    counts = records.groupby(["gene_id", "split"]).size().unstack(fill_value=0)
    if not (counts["train"].eq(327) & counts["val"].eq(17)).all():
        raise ValueError("Each Full400 gene needs 327 training and 17 validation records.")


def read_full400_manifest(path):
    records = read_manifest(path)
    validate_full400(records)
    return records


def read_unseen_manifest(path):
    records = read_manifest(path)
    unseen = records.loc[records["group"].eq("unseen")]
    counts = unseen.groupby("gene_id").size()
    if (
        not unseen["split"].eq("test").all() or len(counts) != UNSEEN_GENES
        or unseen["donor_id"].nunique() != UNSEEN_DONORS or not counts.eq(UNSEEN_DONORS).all()
    ):
        raise ValueError("Expected the NB15 test records for 670 unseen genes and all 421 donors per gene.")
    return unseen.sort_values(["gene_id", "donor_id"])


def read_gene_chromosomes(path):
    windows = pd.read_csv(path, sep="\t", usecols=["gene_id", "chrom"], dtype=str)
    return windows.set_index("gene_id", verify_integrity=True)["chrom"]


def unseen_cohorts(frame):
    yri = frame["population"].eq("YRI")
    return (("All", frame), ("Non-YRI", frame.loc[~yri]), ("YRI", frame.loc[yri]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    records = read_manifest(args.dataset_manifest)
    # Keep NB08 row order because the training seed acts on these rows.
    seen = records.loc[records["group"].isin(SEEN_GROUPS) & records["split"].isin(SEEN_SPLITS)]
    validate_full400(seen)
    write_tsv(seen, args.output)
    print(seen.groupby(["group", "split"]).size().unstack())


if __name__ == "__main__":
    main()
