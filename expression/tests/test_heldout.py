from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import permutations, product
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from threading import Event, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch  # Load the Windows PyTorch runtime before NumPy.
from torch import nn
import h5py
import numpy as np
import pandas as pd

from data_preparation._tables import SEQUENCE_LENGTH, sha256, write_tsv
from data_preparation import haplotypes, prepare_population
from expression import compare_validation, evaluate_unseen, matching_control, prepare_manifest, ridge, train
from expression.compare_validation import RECORD_KEYS, RIDGE_MODEL


class FirstBaseModel(nn.Linear):
    def forward(self, sequence):
        return super().forward(sequence[:, 0, 0]).squeeze(-1)


def fixture_records(gene, group, split, filename):
    labels = np.arange(4, dtype=np.float32)
    return pd.DataFrame({
        "gene_id": gene, "group": group, "split": split, "sequence_file": filename,
        "donor_id": list("abcd"), "sequence_row": np.arange(4),
        "Y": labels, "Z": labels, "P": labels.astype(np.float64),
    })


def write_chromosome(path, records, windows, base):
    with h5py.File(path, "w") as handle:
        handle.attrs.update(complete=True, labels_complete=True, orientation="genomic_forward",
                            variants_applied="SNVs_only", window_sha256=sha256(windows))
        handle["gene_ids"] = records["gene_id"].tolist()
        handle["donor_ids"] = records["donor_id"].tolist()
        for column in ("Y", "Z", "P"):
            handle[column] = records[column].to_numpy()
        sequences = handle.create_dataset("seqs", (len(records), 2, SEQUENCE_LENGTH), dtype=np.uint8)
        sequences[:, 0, 0] = base


def publish_checkpoint(args, scale=1):
    model = FirstBaseModel(4, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(scale * torch.arange(4).reshape(1, 4))
    validation = prepare_manifest.read_manifest(args.full400_manifest).query("split == 'val'")
    predictions = validation[RECORD_KEYS].assign(
        model=args.mode, checkpoint_update=20000, z=validation["Z"], prediction=0.0,
    )
    args.run_dir.mkdir()
    train.publish_best(args.run_dir, {
        "update": 20000,
        "config": {
            "mode": args.mode, "seed": 42, "manifest_sha256": sha256(args.full400_manifest),
            "windows_sha256": sha256(args.windows), "pretrained_weights_sha256": sha256(args.weights),
        },
        "trainable_state_dict": model.state_dict(), "buffers": {},
        "validation": {"predictions": predictions.to_csv(sep="\t", index=False), "gene_metrics": "pearson\n0\n"},
    })


@contextmanager
def tiny_unseen_run(root):
    args = SimpleNamespace(
        run_dir=root / "train", full400_manifest=root / "train.tsv", dataset_manifest=root / "dataset.tsv",
        windows=root / "windows.tsv", weights=root / "weights", donor_population=root / "population.tsv",
        haplotypes_dir=root, mode="head", device=torch.device("cpu"), batch_size=4, shard=0, shards=1,
        output=root / "output", archived_nb14=False,
    )
    args.windows.write_text("gene_id\tchrom\nseen\t1\nunseen-a\t8\nunseen-b\t14\n", encoding="utf-8")
    args.weights.write_bytes(b"fixture pretrained weights")
    validation = fixture_records("seen", "random_split", "val", "chr1.h5")
    full400 = pd.concat([
        validation, validation.iloc[:1].assign(split="train", donor_id="train-donor", sequence_row=len(validation)),
    ], ignore_index=True)
    unseen_a = fixture_records("unseen-a", "unseen", "test", "chr8.h5")
    unseen_b = fixture_records("unseen-b", "unseen", "test", "chr14.h5")
    for chrom, records, base in (("1", full400, 0), ("8", unseen_a, 1), ("14", unseen_b, 1)):
        write_chromosome(root / f"chr{chrom}.h5", records, args.windows, base)
    write_chromosome(root / "replacement.h5", unseen_a, args.windows, 3)
    write_tsv(full400, args.full400_manifest)
    write_tsv(pd.concat([full400, unseen_a, unseen_b], ignore_index=True), args.dataset_manifest)
    write_tsv(pd.DataFrame({"donor_id": list("abcd"), "population": ["CEU", "CEU", "YRI", "YRI"]}),
              args.donor_population)
    publish_checkpoint(args)
    with (
        patch.object(prepare_manifest, "validate_full400"),
        patch.object(prepare_manifest, "UNSEEN_GENES", 2),
        patch.object(prepare_manifest, "UNSEEN_DONORS", 4),
        patch.object(prepare_population, "POPULATION_COUNTS", {"CEU": 2, "YRI": 2}),
        patch.object(evaluate_unseen, "make_model",
                     side_effect=lambda args, device: FirstBaseModel(4, 1, bias=False).to(device)),
    ):
        yield args


class HeldoutTests(unittest.TestCase):
    def test_different_gene_id_on_a_training_chromosome_is_rejected(self):
        train = pd.DataFrame({"gene_id": ["training-gene"], "split": ["train"]})
        test = pd.DataFrame({"gene_id": ["new-gene"]})
        mapping = pd.Series({"training-gene": "1", "new-gene": "2"})
        evaluate_unseen.check_locus_holdout(train, test, mapping)
        mapping.loc["new-gene"] = "1"
        with self.assertRaisesRegex(ValueError, "chromosomes held out"):
            evaluate_unseen.check_locus_holdout(train, test, mapping)

    def test_exact_population_null_matches_exhaustive_permutations(self):
        observed = np.array([-1.5, -0.2, 1.4, 0.3, 2.1])
        predicted = np.array([-1.0, 0.1, 0.2, 2.6, 1.6])
        population = ["CEU", "CEU", "YRI", "YRI", "FIN"]
        shuffles = [
            np.array([*first, *second, predicted[4]])
            for first, second in product(permutations(predicted[:2]), permutations(predicted[2:4]))
        ]
        result = matching_control.matching_metrics(observed, predicted, population)
        expected_r = np.mean([np.corrcoef(observed, trial)[0, 1] for trial in shuffles])
        expected_mse = np.mean([np.mean((observed - trial) ** 2) for trial in shuffles])
        self.assertAlmostEqual(result["matched_null_score"], expected_r)
        self.assertAlmostEqual(result["matched_null_mse"], expected_mse)
        constant = matching_control.matching_metrics(observed, np.ones(len(observed)), population)
        self.assertEqual(constant["matching_gain"], 0.0)

    def test_unseen_run_keeps_using_the_hdf5_it_fingerprinted(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as args:
            target = args.haplotypes_dir / "chr8.h5"
            replacement = target.with_name("replacement.h5")
            old_digest = sha256(target)
            self.assertNotEqual(sha256(replacement), old_digest)
            predict_records = evaluate_unseen.predict_records
            swap_attempted = False

            def replace_after_replay(model, records, *values, **kwargs):
                nonlocal swap_attempted
                result = predict_records(model, records, *values, **kwargs)
                if records["split"].eq("val").all():
                    swap_attempted = True
                    try:
                        replacement.replace(target)
                    except PermissionError:
                        # Windows may protect the already-open chromosome from replacement.
                        self.assertEqual(sha256(target), old_digest)
                return result

            with patch.object(evaluate_unseen, "predict_records", side_effect=replace_after_replay):
                evaluate_unseen.run(args)

            self.assertTrue(swap_attempted)
            output = pd.read_csv(args.output / "test_predictions.tsv.gz", sep="\t")
            report = json.loads((args.output / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(report["haplotypes_sha256"]["chr8.h5"], old_digest)
            self.assertTrue(output["prediction"].eq(1.0).all())

    def test_unseen_run_rejects_hdf5_overwritten_in_place(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as args:
            target = args.haplotypes_dir / "chr8.h5"
            replacement = target.with_name("replacement.h5")
            old_digest = sha256(target)
            predict_records = evaluate_unseen.predict_records

            def overwrite_before_first_gene(model, records, *values, **kwargs):
                if records["gene_id"].eq("unseen-a").all():
                    copyfile(replacement, target)
                return predict_records(model, records, *values, **kwargs)

            with patch.object(evaluate_unseen, "predict_records", side_effect=overwrite_before_first_gene):
                with self.assertRaisesRegex(ValueError, r"HDF5 changed in place.*chr8\.h5"):
                    evaluate_unseen.run(args)
            self.assertNotEqual(sha256(target), old_digest)
            self.assertFalse((args.output / "genes" / "0000.tsv").exists())
            self.assertFalse((args.output / "evaluation.json").exists())

    def test_unseen_resume_rejects_cached_gene_from_another_checkpoint_at_the_same_step(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as args:
            args.shards = 2
            evaluate_unseen.run(args)
            alternate = SimpleNamespace(**vars(args))
            alternate.run_dir = Path(directory) / "other-train"
            alternate.output = Path(directory) / "other-output"
            publish_checkpoint(alternate, scale=-1)
            evaluate_unseen.run(alternate)

            older_gene = args.output / "genes" / "0000.tsv"
            cached_gene = alternate.output / "genes" / "0000.tsv"
            self.assertTrue(pd.read_csv(older_gene, sep="\t")["prediction"].eq(1).all())
            self.assertTrue(pd.read_csv(cached_gene, sep="\t")["prediction"].eq(-1).all())
            copyfile(older_gene, cached_gene)
            with self.assertRaisesRegex(ValueError, r"Cached gene predictions.*evaluation protocol"):
                evaluate_unseen.run(alternate)
            alternate.shard = 1
            with self.assertRaisesRegex(ValueError, r"Cached gene predictions.*evaluation protocol"):
                evaluate_unseen.run(alternate)
            self.assertFalse((alternate.output / "test_predictions.tsv.gz").exists())
            self.assertFalse((alternate.output / "evaluation.json").exists())

    def test_unseen_parallel_shards_accept_a_protocol_published_during_startup(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as first:
            first.shards = 2
            second = SimpleNamespace(**{**vars(first), "shard": 1})
            protocol = first.output / "protocol.json"
            checked_absence, peer_published = Event(), Event()
            exists = Path.exists

            def pause_on_missing_protocol(path):
                present = exists(path)
                if path == protocol and not present and current_thread().name.startswith("first-shard"):
                    checked_absence.set()
                    self.assertTrue(peer_published.wait(12))
                return present

            with (ThreadPoolExecutor(1, thread_name_prefix="first-shard") as pool,
                  patch.object(Path, "exists", new=pause_on_missing_protocol)):
                future = pool.submit(evaluate_unseen.run, first)
                self.assertTrue(checked_absence.wait(12))
                try:
                    evaluate_unseen.run(second)
                    self.assertTrue((first.output / "genes" / "0001.tsv").is_file())
                finally:
                    peer_published.set()
                future.result(timeout=15)
            self.assertTrue((first.output / "evaluation.json").is_file())

    def test_unseen_can_finish_with_a_different_shard_count(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as args:
            args.shards = 2
            evaluate_unseen.run(args)
            saved_gene = sha256(args.output / "genes" / "0000.tsv")
            args.shards = 1
            evaluate_unseen.run(args)
            self.assertEqual(sha256(args.output / "genes" / "0000.tsv"), saved_gene)
            self.assertTrue((args.output / "evaluation.json").is_file())

    def test_unseen_reuses_preflight_fingerprints_until_a_file_changes(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as args:
            args.haplotype_fingerprints = Path(directory) / "fingerprints.json"
            command = ["fingerprint", "--haplotypes-dir", str(args.haplotypes_dir), "--windows",
                       str(args.windows), "--output", str(args.haplotype_fingerprints)]
            with patch.object(sys, "argv", command):
                haplotypes.main()
            args.shards = 2
            with (
                patch.object(haplotypes, "REUSE_PREFLIGHT", True),
                patch.object(haplotypes, "_fingerprint", wraps=haplotypes._fingerprint) as digest,
            ):
                evaluate_unseen.run(args)
                digest.assert_not_called()
                target = args.haplotypes_dir / "chr8.h5"
                target.with_name("replacement.h5").replace(target)
                args.shard = 1
                with self.assertRaisesRegex(ValueError, "cached unseen670 run uses different inputs"):
                    evaluate_unseen.run(args)
                digest.assert_called_once()
                self.assertEqual(Path(digest.call_args.args[0].name), target)

    def test_windows_rehashes_preflight_with_a_stale_digest(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as args:
            target = args.haplotypes_dir / "chr8.h5"
            old_digest = sha256(target)
            with h5py.File(target, "r+") as handle:
                handle["seqs"][0, 0, 0] = 3
            actual_digest = sha256(target)
            self.assertNotEqual(actual_digest, old_digest)
            # Simulate the unchanged file stamp reported after an in-place edit on Windows.
            with target.open("rb") as source:
                stamp = haplotypes._file_stamp(source)
            preflight = Path(directory) / "fingerprints.json"
            preflight.write_text(json.dumps({target.name: {"stamp": stamp, "sha256": old_digest}}),
                                 encoding="utf-8")
            with (
                patch.object(haplotypes, "REUSE_PREFLIGHT", False),
                haplotypes.HaplotypeStore(args.haplotypes_dir, sha256(args.windows),
                                          fingerprints_path=preflight) as store,
            ):
                self.assertEqual(store.open(target.name)["seqs"][0, 0, 0], 3)
                self.assertEqual(store.digests[target.name], actual_digest)

    def test_seen_matching_rejects_different_training_inputs(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as head:
            root = Path(directory)
            for option, digest_name in (("weights", "weights"), ("full400_manifest", "full400_manifest")):
                with self.subTest(input=option):
                    lora = SimpleNamespace(**vars(head))
                    lora.mode = "lora"
                    lora.run_dir = root / f"lora-{option}"
                    changed_path = root / f"other-{option}.tsv"
                    original = getattr(head, option)
                    copyfile(original, changed_path)
                    if option == "full400_manifest":
                        manifest = pd.read_csv(changed_path, sep="\t")
                        manifest.loc[manifest["split"].eq("train"), "donor_id"] = "other-training-donor"
                        manifest.to_csv(changed_path, sep="\t", index=False)
                    else:
                        changed_path.write_bytes(b"a different pretrained checkpoint")
                    setattr(lora, option, changed_path)
                    publish_checkpoint(lora)
                    output = root / f"match-{option}"
                    command = [
                        "matching", "--evaluation", "seen_val", "--manifest", str(head.full400_manifest),
                        "--windows", str(head.windows), "--donor-population", str(head.donor_population),
                        "--head", str(head.run_dir / "best_val_predictions.tsv"),
                        "--lora", str(lora.run_dir / "best_val_predictions.tsv"), "--output", str(output),
                    ]
                    with patch.object(sys, "argv", command):
                        with self.assertRaisesRegex(ValueError, f"seen validation {digest_name} differs"):
                            matching_control.main()
                    self.assertFalse(output.exists())

    def test_full400_comparison_verifies_training_and_scoring_manifests(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as head:
            root = Path(directory)
            records = prepare_manifest.read_manifest(head.full400_manifest)
            validation = records.loc[records["split"].eq("val")]
            ridge, output = root / "ridge.tsv", root / "comparison.tsv"
            write_tsv(validation[RECORD_KEYS].assign(
                model=RIDGE_MODEL, z=validation["Z"], prediction=validation["Z"],
            ), ridge)
            other_manifest = root / "other.tsv"
            records.loc[records["split"].eq("train"), "Z"] += 1
            write_tsv(records, other_manifest)
            lora = SimpleNamespace(**vars(head))
            lora.mode = "lora"
            lora.full400_manifest = other_manifest
            lora.run_dir = root / "lora"
            publish_checkpoint(lora)
            command = [
                "compare", "--manifest", str(head.full400_manifest),
                "--head", str(head.run_dir / "best_val_predictions.tsv"),
                "--lora", str(lora.run_dir / "best_val_predictions.tsv"),
                "--ridge", str(ridge), "--output", str(output),
            ]
            with patch.object(sys, "argv", command):
                with self.assertRaisesRegex(ValueError, "Full400 validation full400_manifest differs"):
                    compare_validation.main()
            self.assertFalse(output.exists())

            lora.run_dir = root / "lora-matched"
            lora.full400_manifest = head.full400_manifest
            publish_checkpoint(lora)
            command[command.index("--lora") + 1] = str(lora.run_dir / "best_val_predictions.tsv")
            command[command.index("--manifest") + 1] = str(other_manifest)
            with patch.object(sys, "argv", command):
                with self.assertRaisesRegex(ValueError, "differs from the scoring Full400 manifest"):
                    compare_validation.main()
            self.assertFalse(output.exists())

            command[command.index("--manifest") + 1] = str(head.full400_manifest)
            with patch.object(sys, "argv", command):
                compare_validation.main()
            self.assertEqual(set(pd.read_csv(output, sep="\t")["model"]), {"head", "lora", RIDGE_MODEL})

    def test_unseen_matching_rejects_different_test_hdf5_versions(self):
        self.assert_unseen_matching_rejected(r"HDF5 provenance differs for chr8\.h5", lora_haplotypes={"chr8.h5": "b" * 64})

    def test_ridge_export_rejects_a_different_training_manifest_or_windows(self):
        with TemporaryDirectory() as directory, tiny_unseen_run(Path(directory)) as head:
            root = Path(directory)
            records = prepare_manifest.read_full400_manifest(head.full400_manifest)
            validation = records.loc[records["split"].eq("val")]
            predictions = validation[RECORD_KEYS].assign(
                model=RIDGE_MODEL, z=validation["Z"], prediction=validation["Z"],
            )
            output = root / "ridge.tsv.gz"
            command = [
                "ridge", "--manifest", str(head.full400_manifest), "--windows", str(head.windows),
                "--haplotypes-dir", str(head.haplotypes_dir), "--vcf-dir", str(root), "--output", str(output),
            ]
            with patch.object(sys, "argv", command), patch.object(ridge, "run_ridge", return_value=predictions):
                ridge.main()
            exported = pd.read_csv(output, sep="\t")
            manifest_digest = sha256(head.full400_manifest)
            self.assertTrue(exported["manifest_sha256"].eq(manifest_digest).all())
            self.assertTrue(exported["windows_sha256"].eq(sha256(head.windows)).all())
            tables = {"head": head.run_dir / "best_val_predictions.tsv", RIDGE_MODEL: output}
            summary = compare_validation.summarize_validation(records, tables, manifest_digest=manifest_digest)
            self.assertEqual(set(summary["model"]), set(tables))

            for column, error in (
                ("manifest_sha256", "ridge_maf05 training manifest differs"),
                ("windows_sha256", "Ridge training manifest or windows differ from head"),
            ):
                with self.subTest(column=column):
                    tables[RIDGE_MODEL] = root / f"other_{column}.tsv"
                    write_tsv(exported.assign(**{column: "f" * 64}), tables[RIDGE_MODEL])
                    with self.assertRaisesRegex(ValueError, error):
                        compare_validation.summarize_validation(records, tables, manifest_digest=manifest_digest)

    def test_unseen_matching_rejects_different_training_inputs(self):
        for name in ("full400_manifest", "weights"):
            with self.subTest(input=name):
                self.assert_unseen_matching_rejected(f"unseen670 {name} differs", lora_inputs={name: "f" * 64})

    def assert_unseen_matching_rejected(self, error, *, lora_inputs=None, lora_haplotypes=None):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            windows = root / "windows.tsv"
            windows.write_text("gene_id\tchrom\nunseen-a\t8\nunseen-b\t14\n", encoding="utf-8")
            records = pd.concat([
                fixture_records("unseen-a", "unseen", "test", "chr8.h5"),
                fixture_records("unseen-b", "unseen", "test", "chr14.h5"),
            ], ignore_index=True)
            manifest = root / "manifest.tsv"
            write_tsv(records, manifest)
            populations = pd.Series(["CEU", "CEU", "YRI", "YRI"], index=list("abcd"))
            paths = {}
            for mode in ("head", "lora"):
                path = root / mode / "test_predictions.tsv.gz"
                table = records[RECORD_KEYS].assign(
                    model=mode, checkpoint_update=20000, population=records["donor_id"].map(populations),
                    z=records["Z"], prediction=records["Z"] * 0.5,
                )
                write_tsv(table, path)
                report = {
                    "mode": mode, "checkpoint_update": 20000, "predictions_sha256": sha256(path),
                    "input_sha256": {"dataset_manifest": sha256(manifest), "windows": sha256(windows),
                                     "full400_manifest": "d" * 64, "weights": "e" * 64},
                    "haplotypes_sha256": {"chr8.h5": "a" * 64, "chr14.h5": "c" * 64},
                }
                if mode == "lora":
                    report["input_sha256"].update(lora_inputs or {})
                    report["haplotypes_sha256"].update(lora_haplotypes or {})
                path.with_name("evaluation.json").write_text(json.dumps(report), encoding="utf-8")
                paths[mode] = path
            output = root / "matching"
            args = [
                "matching", "--evaluation", "unseen_test", "--manifest", str(manifest), "--windows", str(windows),
                "--donor-population", str(root / "population.tsv"), "--head", str(paths["head"]),
                "--lora", str(paths["lora"]), "--output", str(output),
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(matching_control, "read_unseen_manifest", return_value=records),
                patch.object(matching_control, "read_population", return_value=populations),
            ):
                with self.assertRaisesRegex(ValueError, error):
                    matching_control.main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
