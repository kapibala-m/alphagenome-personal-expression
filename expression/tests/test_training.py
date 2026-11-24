from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset
import h5py
import numpy as np
import pandas as pd

from data_preparation._tables import SEQUENCE_LENGTH, sha256
from data_preparation.haplotypes import HaplotypeStore
from expression import prepare_manifest, train
from expression.compare_validation import RECORD_KEYS, aligned_predictions
from expression.core import EpochPairDataset


class ToyDonors(Dataset):
    rc_probability = 0
    max_shift = 0

    def __init__(self):
        self.records = pd.DataFrame({
            "gene_id": "gene-a",
            "donor_id": ["donor-a", "donor-b", "donor-c", "donor-d"],
            "group": "random_split",
            "Z": [3.0, -2.0, 1.0, 0.0],
        })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return {
            "seq": np.full((2, 2, 4), index + 1, dtype=np.float32),
            "z": np.float32(self.records.iloc[index]["Z"]),
        }


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 1, bias=False).requires_grad_(False)
        self.head = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.backbone.weight.fill_(0.25)
            self.head.weight.fill_(0.5)

    def forward(self, seq):
        return self.head(self.backbone(seq.mean(dim=(1, 2)))).squeeze(-1)


def toy_run_args(root):
    for name in ("manifest.tsv", "genes.tsv", "windows.tsv", "weights.safetensors"):
        (root / name).write_text("synthetic fixture\n", encoding="utf-8")
    return SimpleNamespace(
        manifest=root / "manifest.tsv", gene_manifest=root / "genes.tsv",
        windows=root / "windows.tsv", haplotypes_dir=root,
        weights=root / "weights.safetensors", output=root / "run", mode="head",
        seed=42, validation_seed=42, lr=0.0001, weight_decay=0.001,
        single_weight=0.01, pairs_per_gpu=1, accumulation=1, max_updates=3,
        warmup_updates=1, validate_every=1, checkpoint_every=1, log_every=1,
        val_batch_size=4, val_genes_per_group=0, stop_after=None,
        max_session_minutes=0, resume=False,
    )


@contextmanager
def toy_training(args):
    training = EpochPairDataset(ToyDonors(), lambda seq, **_: seq, args.seed)
    local_dist = SimpleNamespace(
        init_process_group=lambda *a, **kw: None,
        barrier=lambda: None,
        all_gather_object=lambda values, state: values.__setitem__(0, state),
        all_reduce=lambda *a, **kw: None,
        destroy_process_group=lambda: None,
        ReduceOp=torch.distributed.ReduceOp,
    )
    with (
        patch.object(train, "arguments", return_value=args),
        patch.object(train, "make_data", return_value=(training, ToyDonors())),
        patch.object(train, "make_model", side_effect=lambda *_: ToyModel()),
        patch.object(train, "DDP", side_effect=lambda model, **_: model),
        patch.object(train, "dist", local_dist),
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.dict(os.environ, {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "1"}),
        redirect_stdout(io.StringIO()),
    ):
        yield


class TrainingTests(unittest.TestCase):
    def test_full400_rejects_legacy_haplotype_length(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            names = root / "genes.tsv"
            names.write_text("gene_id\tauthor_gene_name\ngene-a\tgene-a\n", encoding="utf-8")
            windows = root / "windows.tsv"
            windows.write_text("gene_id\tchrom\ngene-a\t1\n", encoding="utf-8")
            records = ToyDonors().records.assign(
                split=["train", "train", "val", "val"],
                Y=np.zeros(4, dtype=np.float32),
                P=np.zeros(4, dtype=np.float64),
                sequence_file="chr1.h5",
                sequence_row=np.arange(4),
            )
            args = SimpleNamespace(
                manifest=root / "full400.tsv", gene_manifest=names, windows=windows,
                haplotypes_dir=root, seed=42, validation_seed=42, val_genes_per_group=0,
            )

            def write_chromosome(length):
                with h5py.File(root / "chr1.h5", "w") as handle:
                    handle.attrs.update(
                        complete=True, labels_complete=True, orientation="genomic_forward",
                        variants_applied="SNVs_only", window_sha256=sha256(windows),
                    )
                    handle.create_dataset("seqs", shape=(4, 2, length), dtype=np.uint8)

            with patch.object(train, "read_full400_manifest", return_value=records):
                write_chromosome(SEQUENCE_LENGTH)
                with HaplotypeStore(root, sha256(windows)) as store:
                    training, validation = train.make_data(args, store=store)
                    self.assertEqual((len(training), len(validation)), (2, 2))

                windows.write_text("gene_id\tchrom\ngene-a\t2\n", encoding="utf-8")
                with HaplotypeStore(root, sha256(windows)) as store:
                    with self.assertRaisesRegex(ValueError, "Window table mismatch"):
                        train.make_data(args, store=store)

                write_chromosome(49_152)
                with HaplotypeStore(root, sha256(windows)) as store:
                    with self.assertRaisesRegex(ValueError, "131,072"):
                        train.make_data(args, store=store)

    def test_rank_one_uses_the_directory_decision_from_rank_zero(self):
        with TemporaryDirectory() as directory:
            args = toy_run_args(Path(directory))
            decision = []

            def broadcast(state, src):
                self.assertEqual(src, 0)
                if decision:
                    state[:] = decision
                else:
                    decision.extend(state)

            with patch.object(train.dist, "broadcast_object_list", side_effect=broadcast):
                self.assertFalse(train.should_resume(args, rank=0, world=2))
                args.output.mkdir()
                (args.output / "config.json").write_text("{}", encoding="utf-8")
                self.assertFalse(train.should_resume(args, rank=1, world=2))

    def test_restart_initial_validation_without_a_committed_checkpoint(self):
        with TemporaryDirectory() as directory:
            args = toy_run_args(Path(directory))
            with toy_training(args):
                with patch.object(train, "evaluation_metrics", side_effect=InterruptedError("validation interrupted")):
                    with self.assertRaises(InterruptedError):
                        train.main()
                self.assertTrue((args.output / "config.json").is_file())
                self.assertFalse((args.output / "last.pt").exists())
                args.resume = True
                train.main()
            last = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(last["update"], args.max_updates)

    def test_full400_resume_tracks_hdf5_content_and_allows_a_weights_path_change(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = toy_run_args(root)
            args.stop_after = 1
            records = ToyDonors().records.assign(
                split=["train", "train", "val", "val"], Y=0.0, P=0.0,
                sequence_file="chr1.h5", sequence_row=np.arange(4),
            )
            records.to_csv(args.manifest, sep="\t", index=False)
            args.gene_manifest.write_text("gene_id\tauthor_gene_name\ngene-a\tgene-a\n", encoding="utf-8")
            h5_path = root / "chr1.h5"
            with h5py.File(h5_path, "w") as handle:
                handle.attrs.update(complete=True, labels_complete=True, orientation="genomic_forward",
                                    variants_applied="SNVs_only", window_sha256=sha256(args.windows))
                handle["gene_ids"] = records["gene_id"].tolist()
                handle["donor_ids"] = records["donor_id"].tolist()
                for column, dtype in (("Y", np.float32), ("Z", np.float32), ("P", np.float64)):
                    handle[column] = records[column].to_numpy(dtype=dtype)
                handle.create_dataset("seqs", (4, 2, SEQUENCE_LENGTH), dtype=np.uint8)
                handle["seqs"][:, :, 0] = 1
            original = h5_path.read_bytes()
            alternate_weights = root / "identical.safetensors"
            copyfile(args.weights, alternate_weights)
            load_data = train.make_data
            with (toy_training(args), patch.object(train, "make_data", wraps=load_data),
                  patch.object(prepare_manifest, "validate_full400")):
                train.main()
                last_path = args.output / "last.pt"
                saved = sha256(last_path)
                args.resume, args.stop_after = True, None
                args.weights = alternate_weights
                with h5py.File(h5_path, "r+") as handle:
                    handle["seqs"][0, 0, 0] = 3
                with self.assertRaisesRegex(ValueError, "input contents changed"):
                    train.main()
                self.assertEqual(sha256(last_path), saved)
                h5_path.write_bytes(original)
                train.main()
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            self.assertEqual(last["update"], args.max_updates)
            self.assertEqual(last["config"]["haplotypes_sha256"], {"chr1.h5": sha256(h5_path)})
            self.assertEqual(last["config"]["weights"], str(alternate_weights))

    def test_resume_repairs_best_checkpoint_and_predictions_after_interruption(self):
        with TemporaryDirectory() as directory:
            args = toy_run_args(Path(directory))
            output = args.output
            observed = ToyDonors().records.set_index(RECORD_KEYS)["Z"]
            original_eval = train.evaluation_metrics
            original_save = train.atomic_save
            scores = iter([2.0, 1.0, 3.0, 4.0])

            def planned_evaluation(*values):
                metrics, predictions, genes = original_eval(*values)
                score = next(scores)
                metrics["val_all_pairs_mse"] = score
                predictions["prediction"] = score
                return metrics, predictions, genes

            def interrupted_save(payload, path):
                if path.name == "best.pt" and payload["update"] == 1:
                    raise OSError("simulated best checkpoint write interruption")
                original_save(payload, path)

            with (
                toy_training(args),
                patch.object(train, "evaluation_metrics", side_effect=planned_evaluation),
            ):
                with patch.object(train, "atomic_save", side_effect=interrupted_save):
                    with self.assertRaisesRegex(OSError, "simulated best checkpoint"):
                        train.main()
                with self.assertRaisesRegex(ValueError, "best checkpoint and predictions do not match"):
                    aligned_predictions(output / "best_val_predictions.tsv", observed, "head")
                args.resume = True
                train.main()

            best = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
            last = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
            predictions = pd.read_csv(output / "best_val_predictions.tsv", sep="\t")
            self.assertEqual(last["update"], 3)
            self.assertEqual(best["update"], 1)
            self.assertTrue(predictions["checkpoint_update"].eq(best["update"]).all())
            self.assertTrue(predictions["model"].eq("head").all())
            self.assertTrue(predictions["prediction"].eq(best["best_val_all_pairs_mse"]).all())
            recovered = aligned_predictions(output / "best_val_predictions.tsv", observed, "head")
            self.assertTrue(recovered.eq(best["best_val_all_pairs_mse"]).all())

    def test_resume_validates_the_stopped_final_update(self):
        with TemporaryDirectory() as directory:
            args = toy_run_args(Path(directory))
            args.max_updates = args.validate_every = 2
            handlers = {}
            optimizer_step = torch.optim.AdamW.step
            updates = 0

            def stop_on_validation_step(optimizer, *values, **kwargs):
                nonlocal updates
                result = optimizer_step(optimizer, *values, **kwargs)
                updates += 1
                if updates == 2:
                    handlers[train.signal.SIGTERM](train.signal.SIGTERM, None)
                return result

            with toy_training(args), patch.object(train.signal, "signal", side_effect=handlers.__setitem__):
                with patch.object(torch.optim.AdamW, "step", new=stop_on_validation_step):
                    train.main()
                last = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(last["update"], 2)
                self.assertEqual([row["update"] for row in last["history"]], [0])

                args.resume = True
                train.main()

            last = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
            predictions = pd.read_csv(args.output / "last_val_predictions.tsv", sep="\t")
            self.assertEqual(last["update"], 2)
            self.assertEqual([row["update"] for row in last["history"]], [0, 2])
            self.assertTrue(predictions["checkpoint_update"].eq(2).all())

    def test_off_schedule_pause_preserves_best_checkpoint_selection(self):
        with TemporaryDirectory() as directory:
            args = toy_run_args(Path(directory))
            args.max_updates = 4
            args.validate_every = args.checkpoint_every = 2
            uninterrupted = args.output
            resumed = args.output.with_name("resumed")
            optimizer_step = torch.optim.AdamW.step
            evaluation = train.evaluation_metrics
            scores = {0: 3.0, 1: 0.5, 2: 2.0, 4: 1.0}
            update = 0

            def track_update(optimizer, *values, **kwargs):
                nonlocal update
                result = optimizer_step(optimizer, *values, **kwargs)
                update += 1
                return result

            def evaluate(*values):
                metrics, predictions, genes = evaluation(*values)
                metrics["val_all_pairs_mse"] = scores[update]
                return metrics, predictions, genes

            with (
                toy_training(args),
                patch.object(torch.optim.AdamW, "step", new=track_update),
                patch.object(train, "evaluation_metrics", side_effect=evaluate),
            ):
                train.main()
                update = 0
                args.output = resumed
                args.stop_after = 1
                train.main()
                paused = torch.load(resumed / "last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(paused["update"], 1)

                args.stop_after = None
                args.resume = True
                train.main()

            for output in (uninterrupted, resumed):
                best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
                self.assertEqual(best["update"], 4)
                history = pd.read_csv(output / "validation_history.tsv", sep="\t")
                self.assertEqual(history["update"].tolist(), [0, 2, 4])


if __name__ == "__main__":
    unittest.main()
