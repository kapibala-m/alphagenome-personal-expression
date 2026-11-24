"""Create the original 131,072-bp windows directly from the gene manifest."""

import argparse
from pathlib import Path

import pandas as pd

from ._tables import SEQUENCE_LENGTH, write_tsv


def prepare_windows(genes, fasta_index):
    if genes.empty or not genes["gene_id"].is_unique or genes["gene_id"].isna().any():
        raise ValueError("Expected a nonempty gene manifest with unique gene IDs.")
    if not genes["strand"].isin(["+", "-"]).all():
        raise ValueError("Gene strands must be + or -.")

    chromosome_lengths = pd.read_csv(
        fasta_index, sep="\t", header=None, usecols=[0, 1], names=["chrom", "length"],
        dtype={"chrom": str, "length": "int64"},
    ).set_index("chrom", verify_integrity=True)["length"]
    length = genes["chrom"].map(chromosome_lengths)

    # The NB04 anchor and NB08 symmetric extension give the same coordinates.
    start = genes["tss_0based"] + genes["strand"].eq("+").astype(int) - SEQUENCE_LENGTH // 2
    end = start + SEQUENCE_LENGTH
    if length.isna().any() or start.isna().any() or (start < 0).any() or (end > length).any():
        raise ValueError("Some gene windows fall outside their indexed reference contig.")

    return genes.assign(window_start_0based=start, window_end_0based_exclusive=end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-manifest", required=True, type=Path)
    parser.add_argument("--fasta-index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    genes = pd.read_csv(
        args.gene_manifest, sep="\t", dtype={"gene_id": str, "chrom": str, "tss_0based": "int64"},
    )
    windows = prepare_windows(genes, args.fasta_index)
    write_tsv(windows, args.output)
    print(f"Wrote {len(windows):,} windows to {args.output}")


if __name__ == "__main__":
    main()
