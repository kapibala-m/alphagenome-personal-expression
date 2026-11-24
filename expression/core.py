"""Sampling and evaluation shared by NB13 head-only and LoRA training."""
import hashlib
import json
import random

import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler, Subset
import numpy as np
import pandas as pd

from .validation import nb15_pearson


class EpochPairDataset(Dataset):
    """Visit every anchor once; choose its partner independently of read order."""
    def __init__(self, base, augment_fn, seed):
        self.base, self.augment_fn, self.seed = base, augment_fn, int(seed)
        self.records = base.records
        self.groups = self.records.groupby("gene_id", sort=False).indices
        self.position = np.empty(len(self.records), dtype=np.int64)
        for rows in self.groups.values():
            assert len(rows) >= 2
            self.position[rows] = np.arange(len(rows))
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def plan(self, index):
        index = int(index)
        rng = np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.epoch, index]
        ))
        rows = self.groups[self.records.iloc[index]["gene_id"]]
        k = int(rng.integers(len(rows) - 1))
        k += k >= self.position[index]  # Uniform over everyone except anchor.
        partner = int(rows[k])
        rc = bool(rng.random() < self.base.rc_probability)
        shift = int(rng.integers(-self.base.max_shift, self.base.max_shift + 1))
        return partner, rc, shift

    def __getitem__(self, index):
        partner, rc, shift = self.plan(index)
        first, second = self.base[index], self.base[partner]
        seq = self.augment_fn(
            np.stack([first["seq"], second["seq"]]),
            reverse_complement=rc, shift_bp=shift,
        )
        return {
            "seq1": seq[0], "seq2": seq[1],
            "z1": np.float32(first["z"]), "z2": np.float32(second["z"]),
            "anchor": int(index), "partner": partner,
            "rc": rc, "shift": shift,
        }


def train_batches(dataset, completed_updates, batch_size, accumulation,
                  rank, world_size, seed):
    global_batch = batch_size * accumulation * world_size
    assert len(dataset) % global_batch == 0, "Epoch must end at an update boundary."
    updates_per_epoch = len(dataset) // global_batch
    epoch, offset_updates = divmod(completed_updates, updates_per_epoch)
    while True:
        dataset.epoch = epoch
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank,
            shuffle=True, seed=seed, drop_last=False,
        )
        sampler.set_epoch(epoch)
        # Skip indices, not HDF5 reads or stochastic dataset calls.
        offset = offset_updates * accumulation * batch_size
        indices = list(sampler)[offset:]
        loader = DataLoader(
            Subset(dataset, indices), batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=False,
            generator=torch.Generator().manual_seed(seed + epoch * world_size + rank),
        )
        yield from loader
        epoch, offset_updates = epoch + 1, 0


def advance_trace(previous, batch, update, microbatch):
    item = {k: batch[k].tolist() for k in ["anchor", "partner", "rc", "shift"]}
    item.update(update=update, microbatch=microbatch)
    return hashlib.sha256((previous + json.dumps(item, sort_keys=True)).encode()).hexdigest()


def lr_multiplier(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return 0.5 * (1 + np.cos(np.pi * progress))


def evaluation_metrics(records, predictions, single_weight, validation_seed=42):
    table = records[["gene_id", "donor_id", "group", "Z"]].copy()
    table = table.rename(columns={"Z": "z"}).reset_index(drop=True)
    table["prediction"] = np.asarray(predictions, dtype=np.float64)
    assert np.isfinite(table[["z", "prediction"]].to_numpy()).all()
    rng, rows = np.random.default_rng(validation_seed), []
    # Same gene order and cyclic partner construction as the NB11 wrapper.
    for gene_id, frame in table.groupby("gene_id", sort=False):
        assert frame["group"].nunique() == 1
        y = frame["z"].to_numpy(dtype=np.float64)
        p = frame["prediction"].to_numpy(dtype=np.float64)
        n = len(y)
        assert n >= 2
        e = p - y
        order = rng.permutation(n)
        partner = np.empty(n, dtype=np.int64)
        partner[order] = np.roll(order, -1)
        pearson, score = nb15_pearson(y, p)
        rows.append({
            "gene_id": gene_id, "group": frame["group"].iloc[0], "n_donors": n,
            "pearson": pearson, "pearson_score": score,
            "all_pairs_mse": float(2 * np.sum((e - e.mean()) ** 2) / (n - 1)),
            "fixed_pair_mse": float(np.mean((e - e[partner]) ** 2)),
            "single_mse": float(np.mean(e ** 2)), "mean_bias": float(e.mean()),
            "zero_all_pairs_mse": float(2 * np.sum((y - y.mean()) ** 2) / (n - 1)),
            "zero_single_mse": float(np.mean(y ** 2)),
        })
    genes = pd.DataFrame(rows)
    result = {
        "val_all_pairs_mse": float(genes["all_pairs_mse"].mean()),
        "val_pairwise_mse": float(genes["fixed_pair_mse"].mean()),
        "val_single_mse": float(genes["single_mse"].mean()),
        "val_gene_bias_rmse": float(np.sqrt(np.mean(genes["mean_bias"] ** 2))),
        "zero_all_pairs_mse": float(genes["zero_all_pairs_mse"].mean()),
        "zero_single_mse": float(genes["zero_single_mse"].mean()),
    }
    result["val_combined_all_pairs_loss"] = result["val_all_pairs_mse"] + single_weight * result["val_single_mse"]
    for group, frame in genes.groupby("group"):
        result[f"{group}_mean_pearson"] = float(frame["pearson_score"].mean())
        result[f"{group}_valid_pearson_genes"] = int(frame["pearson"].notna().sum())
        result[f"{group}_scored_genes"] = int(frame["pearson_score"].notna().sum())
    return result, table, genes


def capture_rng(device):
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
