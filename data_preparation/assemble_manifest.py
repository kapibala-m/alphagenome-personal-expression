"""Align split and label records to the verified chromosome HDF5 row indices."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ._tables import (
    LABEL_COLUMNS, LABEL_DTYPES, PAIR_COLUMNS, read_labels, sha256, validate_haplotype_header, write_tsv,
)


def read_chromosome(path, labels, windows_digest):
    with h5py.File(path, "r") as handle:
        validate_haplotype_header(handle, path, windows_digest)

        pairs = pd.MultiIndex.from_arrays(
            [handle[name].asstr()[:].reshape(-1) for name in ["gene_ids", "donor_ids"]],
            names=PAIR_COLUMNS,
        )
        if not pairs.is_unique or len(pairs) != len(labels) or not pairs.isin(labels.index).all():
            raise ValueError(f"HDF5 gene–donor identities disagree with the labels: {path}")
        if handle["seqs"].shape[0] != len(pairs):
            raise ValueError(f"HDF5 sequence and identity row counts differ: {path}")

        expected = labels.loc[pairs]
        locations = pd.DataFrame(index=pairs)
        for name, dtype in LABEL_DTYPES.items():
            stored = handle[name][:]
            if stored.dtype != np.dtype(dtype):
                raise ValueError(f"Unexpected {name} dtype: {path}")
            # Historic TSV readers can differ in the last digits of a floating-point value.
            np.testing.assert_allclose(stored, expected[name].to_numpy(), rtol=2 * np.finfo(dtype).eps, atol=0)
            locations[name] = stored
        locations["sequence_file"] = path.name
        locations["sequence_row"] = np.arange(len(pairs), dtype=np.int64)
    return locations


def assemble_manifest(windows_path, labels_path, haplotype_dir):
    windows = pd.read_csv(
        windows_path, sep="\t", usecols=["gene_id", "chrom"], dtype=str,
    ).set_index("gene_id", verify_integrity=True)
    labels = read_labels(labels_path).set_index(PAIR_COLUMNS)
    chromosomes = labels.index.get_level_values("gene_id").map(windows["chrom"])
    if chromosomes.isna().any():
        raise ValueError("Some labeled genes have no chromosome assignment.")

    windows_digest = sha256(windows_path)
    locations = pd.concat([
        read_chromosome(haplotype_dir / f"chr{chrom}.h5", rows, windows_digest)
        for chrom, rows in labels.groupby(chromosomes, sort=False)
    ])
    manifest = labels[["group", "split"]].join(locations, validate="one_to_one").reset_index()
    return manifest[[*LABEL_COLUMNS, "sequence_file", "sequence_row"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--haplotypes-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifest = assemble_manifest(args.windows, args.labels, args.haplotypes_dir)
    write_tsv(manifest, args.output)
    print(f"Wrote {len(manifest):,} manifest records to {args.output}")


if __name__ == "__main__":
    main()
