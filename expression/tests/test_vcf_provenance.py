from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from data_preparation._tables import SEQUENCE_LENGTH, write_tsv
from data_preparation.assemble_manifest import assemble_manifest
from data_preparation import build_haplotypes
from expression import ridge
from expression.ridge import run_ridge


class RidgeTests(unittest.TestCase):
    def test_ridge_rejects_vcf_changed_outside_the_spot_checks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                chrom="1", out_dir=root, legacy_h5=None,
                windows=root / "windows.tsv", labels=root / "labels.tsv",
                fasta=root / "reference.fa", vcf=root / "chr1.vcf.gz",
            )
            donors = [f"donor-{index:02d}" for index in range(12)]
            dosages = [0, 1, 2] * 4
            labels = pd.DataFrame({
                "gene_id": "gene-a", "group": "random_split", "donor_id": donors,
                "split": ["train"] * 9 + ["val"] * 3,
                "Y": dosages, "Z": dosages, "P": 50,
            })
            windows = pd.DataFrame([{
                "gene_id": "gene-a", "gene_group": "random_split", "chrom": "1",
                "window_start_0based": 0, "window_end_0based_exclusive": SEQUENCE_LENGTH,
            }])
            write_tsv(labels, args.labels)
            write_tsv(windows, args.windows)
            args.fasta.write_text(">1\n" + "A" * SEQUENCE_LENGTH + "\n", encoding="ascii")

            def vcf_calls(doses):
                genotypes = ["0|0", "0|1", "1|1"]
                samples = [f"{donor}={genotypes[dose]}" for donor, dose in zip(donors, doses)]
                return "\t".join(["1", "60001", "A", "C", *samples]) + "\n"

            def run_command(command):
                source = args.fasta if command[0] == "samtools" else args.vcf
                return source.read_text(encoding="ascii")

            matching_calls = vcf_calls(dosages)
            changed_calls = vcf_calls(dosages[:-2] + [2, 1])
            with patch.object(build_haplotypes, "run_command", side_effect=run_command):
                args.vcf.write_text(matching_calls, encoding="ascii")
                build_haplotypes.write_chromosome(args)
                with h5py.File(root / "chr1.h5", "r") as handle:
                    assigned = handle["seqs"][:]
                    expected_phase = np.asarray([(0, 0), (0, 1), (1, 1)] * 4)
                    np.testing.assert_array_equal(assigned[:, :, 60000], expected_phase)
                    np.testing.assert_array_equal(np.count_nonzero(assigned, axis=2), expected_phase)
                    np.testing.assert_array_equal(
                        np.count_nonzero(assigned[:, 0] != assigned[:, 1], axis=1), expected_phase[:, 0] != expected_phase[:, 1],
                    )
                records = assemble_manifest(args.windows, args.labels, root)
                baseline = run_ridge(records, args.windows, root, root)
                self.assertEqual(baseline["donor_id"].tolist(), donors[-3:])

                native_sha256 = ridge.sha256

                def swap_after_hash(path):
                    digest = native_sha256(path)
                    if path == args.vcf:
                        args.vcf.write_text(changed_calls, encoding="ascii")
                    return digest

                with patch.object(ridge, "sha256", side_effect=swap_after_hash):
                    with self.assertRaisesRegex(ValueError, "VCF or index changed during the run"):
                        run_ridge(records, args.windows, root, root)

                # The first train and validation donors still have the original calls.
                args.vcf.write_text(changed_calls, encoding="ascii")
                with self.assertRaisesRegex(ValueError, "VCF SHA-256 mismatch"):
                    run_ridge(records, args.windows, root, root)

                # Historical NB08 chromosome files do not carry a VCF digest.
                with h5py.File(root / "chr1.h5", "r+") as handle:
                    del handle.attrs["vcf_sha256"]
                with self.assertRaisesRegex(ValueError, "VCF dosage mismatch"):
                    run_ridge(records, args.windows, root, root)
                args.vcf.write_text("", encoding="ascii")
                with self.assertRaisesRegex(ValueError, "positions missing from the VCF"):
                    run_ridge(records, args.windows, root, root)
                args.vcf.write_text(matching_calls, encoding="ascii")
                pd.testing.assert_frame_equal(run_ridge(records, args.windows, root, root), baseline)

                args.out_dir = root / "replace-index"
                index = args.vcf.with_name(args.vcf.name + ".tbi")
                index.write_bytes(b"original index")

                def swap_index(command):
                    if command[0] == "bcftools":
                        index.write_bytes(b"changed index")
                    return run_command(command)

                with patch.object(build_haplotypes, "run_command", side_effect=swap_index):
                    with self.assertRaisesRegex(ValueError, "VCF or index changed during the run"):
                        build_haplotypes.write_chromosome(args)
                self.assertFalse((args.out_dir / "chr1.h5").exists())


if __name__ == "__main__":
    unittest.main()
