from contextlib import contextmanager
import hashlib
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PAIR_COLUMNS = ["gene_id", "donor_id"]
SPLIT_COLUMNS = [*PAIR_COLUMNS, "group", "split"]
LABEL_DTYPES = {"Y": np.float32, "Z": np.float32, "P": np.float64}
LABEL_COLUMNS = [*SPLIT_COLUMNS, *LABEL_DTYPES]
SEQUENCE_LENGTH = 131_072
LEGACY_LENGTH = 49_152


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_stamp(stat):
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino


def validate_haplotype_header(handle, path, windows_digest):
    seqs = handle["seqs"]
    if seqs.shape[1:] != (2, SEQUENCE_LENGTH) or seqs.dtype != np.dtype(np.uint8):
        raise ValueError(
            f"Expected diploid {SEQUENCE_LENGTH:,}-bp uint8 sequences in {path}. "
            f"Found shape {seqs.shape} and dtype {seqs.dtype}."
        )
    if not handle.attrs.get("complete", False) or not handle.attrs.get("labels_complete", False):
        raise ValueError(f"Expected a complete, labeled chromosome file: {path}")
    if handle.attrs.get("orientation") != "genomic_forward" or handle.attrs.get("variants_applied") != "SNVs_only":
        raise ValueError(f"Expected genomic-forward SNV-only haplotypes: {path}")
    if handle.attrs.get("window_sha256") != windows_digest:
        raise ValueError(
            f"Window table mismatch for {path}. "
            "Use the window table that built this HDF5 or rebuild the chromosome."
        )


@contextmanager
def staged_output(path, *, allow_identical=False):
    """Publish one complete file and clean up a failed write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=path.name + ".", suffix=".partial") as stage:
        # Keep the basename stable because gzip includes it in the file header.
        partial = Path(stage) / (path.name + ".partial")
        yield partial
        try:
            link(partial, path)
        except FileExistsError:
            if allow_identical and sha256(partial) == sha256(path):
                return
            raise FileExistsError(f"Output already exists: {path}") from None


def write_tsv(frame, path):
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    with staged_output(path, allow_identical=True) as partial:
        frame.to_csv(partial, sep="\t", index=False, compression=compression)


def _read_records(path, columns, dtype):
    records = pd.read_csv(
        path, sep="\t", usecols=columns, dtype=dtype, float_precision="round_trip",
    )
    if records.empty or records.isna().any().any() or records.duplicated(PAIR_COLUMNS).any():
        raise ValueError(f"Missing or duplicate gene–donor records: {path}")
    if not records["split"].isin(["train", "val", "test"]).all():
        raise ValueError(f"Unexpected donor split in {path}")
    return records[columns]


def read_splits(path):
    return _read_records(path, SPLIT_COLUMNS, str)


def read_labels(path):
    records = _read_records(
        path, LABEL_COLUMNS, {**dict.fromkeys(SPLIT_COLUMNS, str), **LABEL_DTYPES},
    )
    if not np.isfinite(records[list(LABEL_DTYPES)].to_numpy()).all():
        raise ValueError(f"Nonfinite expression labels in {path}")
    return records
