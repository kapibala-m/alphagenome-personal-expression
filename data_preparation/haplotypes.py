"""Keep NB08 chromosome handles bound to the bytes used for provenance."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path

import h5py

from ._tables import file_stamp, sha256, staged_output, validate_haplotype_header


# Windows file stamps can retain their old values after an in-place edit.
REUSE_PREFLIGHT = os.name == "posix"


def _file_stamp(source):
    return file_stamp(os.fstat(source.fileno()))


def _fingerprint(source):
    source.seek(0)
    return hashlib.file_digest(source, "sha256").hexdigest()


class HaplotypeStore:
    def __init__(self, directory, windows_digest, expected_digests=None, *, fingerprints_path=None):
        self.directory = directory
        self.windows_digest = windows_digest
        self.expected_digests = expected_digests
        self._fingerprints = {}
        if REUSE_PREFLIGHT and fingerprints_path is not None:
            self._fingerprints = json.loads(fingerprints_path.read_text(encoding="utf-8"))
        self.digests = {}
        self.handles = {}
        self._sources = {}
        self.files = ExitStack()

    def __enter__(self):
        try:
            for filename in self.expected_digests or ():
                self.open(filename)
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.files.close()
        self.handles.clear()
        self._sources.clear()

    @contextmanager
    def _open_file(self, filename):
        path = self.directory / filename
        # Hash the same open file that HDF5 reads, even if the path is replaced.
        with path.open("rb") as source:
            stamp = _file_stamp(source)
            with h5py.File(source, "r") as handle:
                validate_haplotype_header(handle, path, self.windows_digest)
                prior = self._fingerprints.get(filename, {})
                # Reuse a local preflight only when the open file has the recorded identity and timestamps.
                digest = prior.get("sha256") if stamp[-1] and prior.get("stamp") == list(stamp) else None
                if not digest:
                    digest = _fingerprint(source)
                if _file_stamp(source) != stamp:
                    raise ValueError(f"HDF5 changed while fingerprinting {path}.")
                if self.expected_digests is not None and digest != self.expected_digests.get(filename):
                    raise ValueError(f"HDF5 content mismatch for {path}. Use the file recorded in the input protocol.")
                self.digests[filename] = digest
                self._sources[filename] = (source, stamp)
                yield handle

    def open(self, filename):
        if filename not in self.handles:
            self.handles[filename] = self.files.enter_context(self._open_file(filename))
        return self.handles[filename]

    def verify_unchanged(self, filenames):
        for filename in filenames:
            source, original = self._sources[filename]
            current = _file_stamp(source)
            if current == original:
                continue
            # Replacing a path can change ctime on the old, still-open file.
            if (
                current[:2] != original[:2]
                or _fingerprint(source) != self.digests[filename]
                or _file_stamp(source) != current
            ):
                raise ValueError(f"HDF5 changed in place during this run: {self.directory / filename}.")
            self._sources[filename] = (source, current)

    def read(self, record, region=slice(None)):
        filename = record.sequence_file
        handle = self.open(filename)
        index = int(record.sequence_row)
        if (
            index < 0
            or handle["gene_ids"].asstr()[index] != record.gene_id
            or handle["donor_ids"].asstr()[index] != record.donor_id
        ):
            raise ValueError(f"Gene or donor identity differs from {filename} at row {index}.")
        sequence = handle["seqs"][index, :, region]
        self.verify_unchanged((filename,))
        return sequence


def main():
    parser = argparse.ArgumentParser(description="Fingerprint completed NB08 HDF5 files for parallel jobs.")
    for name in ("haplotypes-dir", "windows", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    filenames = sorted(path.name for path in args.haplotypes_dir.glob("chr*.h5") if path.is_file())
    if not filenames:
        parser.error("The haplotype directory contains no chromosome HDF5 files.")
    with HaplotypeStore(args.haplotypes_dir, sha256(args.windows)) as store:
        for filename in filenames:
            store.open(filename)
        store.verify_unchanged(filenames)
        fingerprints = {
            filename: {"stamp": store._sources[filename][1], "sha256": store.digests[filename]}
            for filename in filenames
        }
        with staged_output(args.output, allow_identical=True) as path:
            path.write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8")
    print(f"Fingerprinted {len(fingerprints)} chromosome files.")


if __name__ == "__main__":
    main()
