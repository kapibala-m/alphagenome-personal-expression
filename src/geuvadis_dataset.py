"""GEUVADIS sequence loading and author-style augmentation."""

import os
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset, get_worker_info


# A=0, C=1, G=2, T=3, N=4.
ONE_HOT_LOOKUP = np.vstack([
    np.eye(4, dtype=np.float32),
    np.zeros((1, 4), dtype=np.float32),
])

def compact_to_one_hot(encoded):
    encoded = np.asarray(encoded)

    assert encoded.dtype == np.uint8
    assert (encoded <= 4).all()

    return ONE_HOT_LOOKUP[encoded]

def apply_augmentation(seq, reverse_complement=False, shift_bp=0):
    """Apply RC first, then shift with zero padding.

    The final two axes must be sequence position and A/C/G/T channels.
    Leading axes, such as haplotypes or paired individuals, are preserved.
    """
    seq = np.asarray(seq)

    assert seq.ndim >= 2
    assert seq.shape[-1] == 4
    assert isinstance(shift_bp, (int, np.integer))
    assert abs(shift_bp) < seq.shape[-2]

    # Always return an independent, contiguous float32 array.
    result = np.array(seq, dtype=np.float32, copy=True, order="C")

    if reverse_complement:
        result = np.flip(result, axis=(-2, -1)).copy()

    if shift_bp != 0:
        result = np.roll(result, int(shift_bp), axis=-2)

        # Remove wrapped bases; padded positions represent unknown bases.
        if shift_bp > 0:
            result[..., :shift_bp, :] = 0
        else:
            result[..., shift_bp:, :] = 0

    return np.ascontiguousarray(result)

def sample_augmentation(rng, rc_probability=0.5, max_shift=3):
    """Draw one transformation, reusable across both individuals of a pair."""
    assert 0 <= rc_probability <= 1
    assert isinstance(max_shift, (int, np.integer))
    assert max_shift >= 0

    reverse_complement = bool(rng.random() < rc_probability)
    shift_bp = (
        int(rng.integers(-max_shift, max_shift + 1))
        if max_shift > 0 else 0
    )

    return reverse_complement, shift_bp

class GeuvadisDataset(Dataset):
    def __init__(
        self,
        manifest,
        haplotype_dir,
        gene_name_map,
        split,
        augment=False,
        rc_probability=0.5,
        max_shift=3,
        return_reverse_complement=False,
        seed=42,
        *,
        haplotype_store=None,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")

        if augment and split != "train":
            raise ValueError("Random augmentation is restricted to training.")

        if augment and return_reverse_complement:
            raise ValueError(
                "Random augmentation and fixed RC views are mutually exclusive."
            )

        if not 0 <= rc_probability <= 1:
            raise ValueError("rc_probability must be between 0 and 1.")

        if not isinstance(max_shift, (int, np.integer)):
            raise ValueError("max_shift must be an integer.")

        if max_shift < 0:
            raise ValueError("max_shift must be nonnegative.")

        self.records = (
            manifest.loc[manifest["split"].eq(split)]
            .reset_index(drop=True)
            .copy()
        )

        if self.records.empty:
            raise ValueError(f"No records for split={split}")

        self.haplotype_dir = Path(haplotype_dir)
        self.gene_name_map = dict(gene_name_map)
        self.split = split
        self.augment = augment
        self.rc_probability = rc_probability
        self.max_shift = int(max_shift)
        self.return_reverse_complement = return_reverse_complement
        self.seed = int(seed)

        # A supplied store belongs to the caller and is used in the reading process.
        self.haplotype_store = haplotype_store
        # HDF5 handles and RNG are initialized inside the reading process.
        self._handles = {}
        self._pid = None
        self._rng = None

    def __len__(self):
        return len(self.records) * (
            2 if self.return_reverse_complement else 1
        )

    def close(self):
        for handle in self._handles.values():
            handle.close()

        self._handles = {}
        self._pid = None
        self._rng = None

    def __getstate__(self):
        # Do not serialize live HDF5 handles when creating workers.
        state = self.__dict__.copy()
        state["_handles"] = {}
        state["_pid"] = None
        state["_rng"] = None
        return state

    def _ensure_process_state(self):
        pid = os.getpid()

        if self._pid != pid:
            self.close()
            self._pid = pid

            worker = get_worker_info()
            seed_components = (
                [self.seed]
                if worker is None
                else [self.seed, int(worker.seed)]
            )

            self._rng = np.random.default_rng(
                np.random.SeedSequence(seed_components)
            )

    def _haplotype_file(self, filename):
        if self.haplotype_store is not None:
            return self.haplotype_store.open(filename)
        if filename not in self._handles:
            handle = h5py.File(self.haplotype_dir / filename, "r")
            if not bool(handle.attrs.get("labels_complete", False)):
                handle.close()
                raise ValueError(f"Labels incomplete: {filename}")
            self._handles[filename] = handle
        return self._handles[filename]

    def __getitem__(self, index):
        index = int(index)

        if index < 0 or index >= len(self):
            raise IndexError(index)

        self._ensure_process_state()

        true_index = (
            index // 2 if self.return_reverse_complement else index
        )
        record = self.records.iloc[true_index]
        filename = record["sequence_file"]
        row = int(record["sequence_row"])

        h5 = self._haplotype_file(filename)

        assert h5["gene_ids"].asstr()[row] == record["gene_id"]
        assert h5["donor_ids"].asstr()[row] == record["donor_id"]

        encoded = h5["seqs"][row]
        assert encoded.ndim == 2 and encoded.shape[0] == 2
        if self.max_shift >= encoded.shape[1]:
            raise ValueError("max_shift must be smaller than the sequence length.")

        seq = compact_to_one_hot(encoded)

        labels = {
            "y": h5["Y"][row],
            "z": h5["Z"][row],
            "p": h5["P"][row],
        }

        for key, value in labels.items():
            assert value == record[key.upper()]

        if self.augment:
            reverse_complement, shift_bp = sample_augmentation(
                self._rng,
                rc_probability=self.rc_probability,
                max_shift=self.max_shift,
            )
        else:
            reverse_complement = bool(
                self.return_reverse_complement and index % 2 == 1
            )
            shift_bp = 0

        seq = apply_augmentation(
            seq,
            reverse_complement=reverse_complement,
            shift_bp=shift_bp,
        )

        return {
            "seq": seq,
            **labels,
            "gene": self.gene_name_map[record["gene_id"]],
            "sample": record["donor_id"],
            "gene_id": record["gene_id"],
            "group": record["group"],
            "split": self.split,
            "true_idx": true_index,
            "reverse_complement": reverse_complement,
            "shift": shift_bp,
        }
