import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import h5py
import numpy as np
import pandas as pd

from data_preparation._tables import SEQUENCE_LENGTH, sha256, write_tsv
from motif_transfer import data, probe, train


class MotifTransferTests(unittest.TestCase):
    def test_resume_rejects_replaced_hdf5_with_stale_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            windows = root / "windows.tsv"
            windows.write_text("synthetic NB08 windows\n", encoding="utf-8")
            weights = root / "weights.safetensors"
            weights.write_text("stub weights\n", encoding="utf-8")
            targets = root / "targets"
            outputs = root / "run"
            windows_digest = sha256(windows)
            layouts = {
                "1": ("seen", ["train"] * 2 + ["val"] * 2 + ["seen_test"] * 2, list("abcdef")),
                "2": ("unseen", ["unseen_test"] * 2, list("ef")),
            }

            def write_chromosome(path, chrom, with_motif):
                _, _, donors = layouts[chrom]
                with h5py.File(path, "w") as handle:
                    handle.attrs.update(
                        complete=True, labels_complete=True, orientation="genomic_forward",
                        variants_applied="SNVs_only", window_sha256=windows_digest,
                    )
                    handle["gene_ids"] = [f"gene-{chrom}"] * len(donors)
                    handle["donor_ids"] = donors
                    sequences = handle.create_dataset("seqs", shape=(len(donors), 2, SEQUENCE_LENGTH), dtype=np.uint8)
                    if with_motif:
                        sequences[0, :, data.COUNT_START:data.COUNT_START + len(data.PATTERN)] = np.tile(
                            data.PATTERN, (2, 1),
                        )

            rows, digests = [], {}
            for chrom, (locus_set, splits, donors) in layouts.items():
                filename = f"chr{chrom}.h5"
                write_chromosome(root / filename, chrom, with_motif=True)
                digests[filename] = sha256(root / filename)
                for index, (donor, split) in enumerate(zip(donors, splits)):
                    rows.append({
                        "gene_id": f"gene-{chrom}", "donor_id": donor, "chrom": chrom,
                        "split": split, "locus_set": locus_set, "sequence_file": filename,
                        "sequence_row": index, "target_shared": float(index == 0),
                        "target_locus_specific": float(index == 0),
                    })
            manifest = targets / "manifest.tsv.gz"
            write_tsv(pd.DataFrame(rows), manifest)
            protocol = {
                "motif": data.MOTIF, "count_bp": data.COUNT_BP, "global_training_scale": 1.0,
                "manifest_sha256": sha256(manifest), "windows_sha256": windows_digest,
                "haplotypes_sha256": digests,
            }
            (targets / "target_protocol.json").write_text(json.dumps(protocol), encoding="utf-8")

            args = [
                "train", "--targets-dir", str(targets), "--windows", str(windows), "--haplotypes-dir", str(root),
                "--weights", str(weights), "--output", str(outputs), "--world", "shared", "--mode", "head",
                "--center-bins", "10",
            ]
            split_sizes = {
                "train": ("seen", 1, 2), "val": ("seen", 1, 2),
                "seen_test": ("seen", 1, 2), "unseen_test": ("unseen", 1, 2),
            }

            def read_training_example(config, load_data, *_args, **_kwargs):
                pairs, _ = load_data(config)
                self.assertEqual(pairs.base[0]["z"], 1.0)

            with (
                patch.object(data, "SPLITS", split_sizes),
                patch.dict(os.environ, {"WORLD_SIZE": "1"}),
                patch.object(train.expression_train, "run_training", side_effect=read_training_example) as trainer,
                patch.object(train, "summarize_completed_run"),
            ):
                with patch.object(sys, "argv", args):
                    train.main()
                replacement = root / "replacement.h5"
                write_chromosome(replacement, "1", with_motif=False)
                replacement.replace(root / "chr1.h5")
                self.assertNotEqual(sha256(root / "chr1.h5"), digests["chr1.h5"])

                with patch.object(sys, "argv", [*args, "--resume"]):
                    with self.assertRaisesRegex(ValueError, r"HDF5 content mismatch.*chr1\.h5"):
                        train.main()
                trainer.assert_called_once()

    def test_edit_summary_excludes_locus_paired_only_in_flank(self):
        rows = []
        cases = {"both": {"central": 0.4, "flanking": 0.05}, "flank-only": {"flanking": 1.0}}
        for gene, regions in cases.items():
            common = {"gene_id": gene, "donor_id": "donor-a", "locus_set": "unseen"}
            rows.append({
                **common, "role": "baseline", "region": "baseline", "direction": "none",
                "true_effect": 0.0, "prediction": 2.0,
            })
            for region, matched_response in regions.items():
                rows.extend([
                    {**common, "role": "active", "region": region, "direction": "create",
                     "true_effect": 0.5, "prediction": 2.25 + 0.5 * matched_response},
                    {**common, "role": "neutral", "region": region, "direction": "create",
                     "true_effect": 0.0, "prediction": 2.25},
                ])

        summary = probe.summarize_responses(pd.DataFrame(rows)).set_index("region")
        self.assertEqual(summary["genes"].to_dict(), {"central": 1, "flanking": 1})
        self.assertAlmostEqual(summary.loc["central", "mean_matched_response"], 0.4)
        self.assertAlmostEqual(summary.loc["flanking", "mean_matched_response"], 0.05)


if __name__ == "__main__":
    unittest.main()
