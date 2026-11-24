"""NB19 sequence locations and the fixed synthetic-target design."""

import json

import numpy as np
import pandas as pd

from data_preparation._tables import PAIR_COLUMNS, SEQUENCE_LENGTH, sha256
from data_preparation.haplotypes import HaplotypeStore


MOTIF = "CACGTG"
PATTERN = np.array(["ACGT".index(base) for base in MOTIF], dtype=np.uint8)
BIN_BP = 128
COUNT_BP = 256 * BIN_BP
COUNT_START = (SEQUENCE_LENGTH - COUNT_BP) // 2
COUNT_END = COUNT_START + COUNT_BP
SPLITS = {
    "train": ("seen", 32, 96),
    "val": ("seen", 32, 32),
    "seen_test": ("seen", 32, 64),
    "unseen_test": ("unseen", 16, 64),
}
WORLDS = ("shared", "locus_specific")


def count_motif(codes):
    """Count exact hits on each haplotype and average the two counts."""
    words = np.lib.stride_tricks.sliding_window_view(codes, len(PATTERN), axis=-1)
    return np.all(words == PATTERN, axis=-1).sum(axis=-1).mean(axis=-1)


def validate_splits(records):
    if records.duplicated(PAIR_COLUMNS).any() or set(records["split"]) != set(SPLITS):
        raise ValueError("Expected unique NB19 gene–donor rows in the four pilot splits.")
    genes, donors, chromosomes = {}, {}, {}
    for split, (locus_set, gene_count, donor_count) in SPLITS.items():
        part = records.loc[records["split"].eq(split)]
        genes[split], donors[split], chromosomes[split] = (
            set(part[name]) for name in ("gene_id", "donor_id", "chrom")
        )
        if (
            len(part) != gene_count * donor_count
            or len(genes[split]) != gene_count
            or len(donors[split]) != donor_count
            or not part["locus_set"].eq(locus_set).all()
        ):
            raise ValueError(f"Unexpected NB19 coverage for {split}.")
    if not genes["train"] == genes["val"] == genes["seen_test"]:
        raise ValueError("Train, validation, and seen test must use the same loci.")
    if records.groupby("gene_id")["chrom"].nunique().ne(1).any():
        raise ValueError("Each gene must have one chromosome.")
    if genes["train"] & genes["unseen_test"] or chromosomes["train"] & chromosomes["unseen_test"]:
        raise ValueError("Seen and unseen loci must occupy disjoint chromosomes.")
    if (
        donors["seen_test"] != donors["unseen_test"]
        or donors["train"] & donors["val"]
        or (donors["train"] | donors["val"]) & donors["seen_test"]
    ):
        raise ValueError("The global donor splits must be disjoint and share one test cohort.")


def read_targets(directory, windows):
    path = directory / "manifest.tsv.gz"
    protocol = json.loads((directory / "target_protocol.json").read_text(encoding="utf-8"))
    if sha256(path) != protocol["manifest_sha256"] or sha256(windows) != protocol["windows_sha256"]:
        raise ValueError("The NB19 target manifest or windows differ from the recorded inputs.")
    scale = protocol["global_training_scale"]
    if not np.isfinite(scale) or scale <= 0 or protocol["motif"] != MOTIF or protocol["count_bp"] != COUNT_BP:
        raise ValueError("Unexpected NB19 motif, counting window, or target scale.")
    records = pd.read_csv(
        path, sep="\t", dtype={"gene_id": str, "donor_id": str, "chrom": str, "sequence_row": "int64"},
        float_precision="round_trip",
    )
    targets = ["target_shared", "target_locus_specific"]
    if records.isna().any().any() or not np.isfinite(records[targets].to_numpy()).all():
        raise ValueError("Missing or invalid NB19 target records.")
    digests = protocol.get("haplotypes_sha256")
    if not isinstance(digests, dict) or set(digests) != set(records["sequence_file"]):
        raise ValueError("Missing NB19 HDF5 content fingerprints. Re-run prepare in a fresh targets directory.")
    validate_splits(records)
    return records, protocol
