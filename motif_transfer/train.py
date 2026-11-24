"""Train and evaluate one NB19 world, mode, and readout span."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd

from data_preparation._tables import sha256, staged_output, write_tsv
from expression import train as expression_train
from expression.core import EpochPairDataset, evaluation_metrics
from expression.inference import predict, restore_parameters
from expression.validation import BEST_VALIDATION_FILE
from src.geuvadis_dataset import compact_to_one_hot
from .data import WORLDS, HaplotypeStore, read_targets


TRAINING = {
    "seed": 42, "validation_seed": 42, "lr": 1e-4, "weight_decay": 1e-3,
    "single_weight": 0.0, "pairs_per_gpu": 1, "accumulation": 8, "max_updates": 2000,
    "warmup_updates": 100, "validate_every": 200, "checkpoint_every": 100, "log_every": 50,
    "val_batch_size": 4, "max_session_minutes": 0,
}


class TargetDataset(Dataset):
    rc_probability = 0.0
    max_shift = 0

    def __init__(self, store, records, world):
        self.store = store
        self.records = records.assign(group="synthetic", Z=records[f"target_{world}"]).reset_index(drop=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        return {"seq": compact_to_one_hot(self.store.read(row)), "z": np.float32(row.Z)}


def no_augmentation(sequence, reverse_complement=False, shift_bp=0):
    assert not reverse_complement and shift_bp == 0
    return sequence


def build_model(args, device):
    model = expression_train.make_model(args, device)
    model.head.center_bins = args.center_bins
    return model


def restore_best(output, weights, targets_dir, windows, device):
    path = output / "best.pt"
    metadata = json.loads((output / BEST_VALIDATION_FILE).read_text(encoding="utf-8"))
    digest = sha256(path)
    if digest != metadata.get("checkpoint_sha256"):
        raise ValueError("The NB19 best checkpoint differs from the saved validation state.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (
        config["mode"] != metadata.get("model") or checkpoint["update"] != metadata.get("update")
        or config["manifest_sha256"] != sha256(targets_dir / "manifest.tsv.gz")
        or config["target_protocol_sha256"] != sha256(targets_dir / "target_protocol.json")
        or config["windows_sha256"] != sha256(windows)
        or config["pretrained_weights_sha256"] != sha256(weights)
    ):
        raise ValueError("The NB19 best checkpoint and input files do not match.")
    model = build_model(SimpleNamespace(
        weights=weights, mode=config["mode"], seed=config["seed"], center_bins=config["center_bins"],
    ), device)
    return restore_parameters(model, checkpoint), config, checkpoint["update"], digest


def summarize_completed_run(args, records, store):
    # The shared trainer created this checkpoint in the current run directory.
    last = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
    if last["update"] != args.max_updates or last["validation_pending"]:
        return
    sample_trace = last["rank_states"][0]["sample_trace"]
    del last
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, config, update, digest = restore_best(args.output, args.weights, args.targets_dir, args.windows, device)
    summary, tables = [], []
    for split in ("val", "seen_test", "unseen_test"):
        dataset = TargetDataset(store, records.loc[records["split"].eq(split)], args.world)
        metrics, table, genes = evaluation_metrics(
            dataset.records, predict(model, dataset), 0.0, args.validation_seed,
        )
        tables.append(table.drop(columns="group").assign(split=split, checkpoint_update=update))
        mse, zero = metrics["val_all_pairs_mse"], metrics["zero_all_pairs_mse"]
        summary.append({
            "world": args.world, "mode": args.mode, "readout_bins": config["center_bins"],
            "split": split, "checkpoint_update": update, "genes": len(genes),
            "variable_target_genes": metrics["synthetic_scored_genes"],
            "mean_pearson_score": metrics["synthetic_mean_pearson"],
            "all_pairs_mse": mse, "zero_all_pairs_mse": zero, "pair_skill": 1 - mse / zero if zero else np.nan,
        })
    predictions = args.output / "evaluation_predictions.tsv.gz"
    write_tsv(pd.concat(tables, ignore_index=True), predictions)
    write_tsv(pd.DataFrame(summary), args.output / "evaluation_summary.tsv")
    report = {
        "best_update": update, "best_checkpoint_sha256": digest,
        "evaluation_predictions_sha256": sha256(predictions), "sample_trace": sample_trace,
    }
    with staged_output(args.output / "evaluation.json", allow_identical=True) as path:
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets-dir", "windows", "haplotypes-dir", "weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--world", choices=WORLDS, required=True)
    parser.add_argument("--mode", choices=("head", "lora"), required=True)
    parser.add_argument("--center-bins", choices=(10, 256), type=int, required=True)
    parser.add_argument("--stop-after", type=int, help="Pause at this update without changing the LR schedule.")
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(**TRAINING)
    args = parser.parse_args()
    if args.center_bins == 256 and args.world != "shared":
        parser.error("The NB19 wide-readout experiment uses the shared target.")
    if args.stop_after is not None and not 0 < args.stop_after <= args.max_updates:
        parser.error("Stop update must be within the NB19 training budget.")
    if os.environ.get("WORLD_SIZE") != "1":
        parser.error("Run NB19 with torchrun --standalone --nproc-per-node=1.")
    for name in ("targets_dir", "windows", "haplotypes_dir", "weights", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.manifest = args.targets_dir / "manifest.tsv.gz"
    records, protocol = read_targets(args.targets_dir, args.windows)
    args.target_protocol_sha256 = sha256(args.targets_dir / "target_protocol.json")

    with expression_train.lock_run(args.output), HaplotypeStore(
        args.haplotypes_dir, protocol["windows_sha256"], protocol["haplotypes_sha256"],
    ) as store:
        def data_for_training(a):
            training = TargetDataset(store, records.loc[records["split"].eq("train")], a.world)
            validation = TargetDataset(store, records.loc[records["split"].eq("val")], a.world)
            return EpochPairDataset(training, no_augmentation, a.seed), validation

        source = Path(__file__).resolve()
        expression_train.run_training(
            args, data_for_training, build_model, extra_sources=(
                source, source.with_name("data.py"), source.parents[1] / "expression" / "inference.py",
                source.parents[1] / "data_preparation" / "haplotypes.py",
            ),
        )
        summarize_completed_run(args, records, store)


if __name__ == "__main__":
    main()
