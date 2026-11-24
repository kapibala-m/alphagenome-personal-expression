from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import pandas as pd

from data_preparation._tables import SEQUENCE_LENGTH, sha256
from data_preparation.assemble_manifest import assemble_manifest
from data_preparation.prepare_population import ANCESTRY_CODES, POPULATION_COUNTS, prepare_population
from data_preparation.prepare_splits import recover_splits


INDIVIDUAL = "Characteristics[individual]"
ANCESTRY = "Characteristics[ancestry category]"
ANCESTRY_FACTOR = "Factor Value[ancestry category]"


def population_inputs(root):
    strata = [name for name, code in ANCESTRY_CODES.items() for _ in range(POPULATION_COUNTS[code])]
    ids = [f"donor-{i:03d}" for i in range(len(strata))]
    meta = pd.DataFrame({
        INDIVIDUAL: ids, "Source Name": ids, "Factor Value[individual]": ids, ANCESTRY: strata,
        ANCESTRY_FACTOR: ["Finland" if label == "Finnish" else label for label in strata],
    })
    cohort, metadata = root / "samples.csv", root / "metadata.tsv"
    pd.DataFrame({
        "sample": ids, "population": np.where(meta[ANCESTRY].eq("Yoruba"), "YRI", "Non-YRI"),
    }).to_csv(cohort, index=False)
    return cohort, metadata, meta


class DataPreparationTests(unittest.TestCase):
    def test_population_labels_must_agree_with_the_author_cohort(self):
        with TemporaryDirectory() as directory:
            cohort, metadata, meta = population_inputs(Path(directory))
            pd.concat([meta, meta.iloc[:1]]).to_csv(metadata, sep="\t", index=False)
            valid = prepare_population(cohort, metadata)
            self.assertEqual(valid["population"].value_counts().to_dict(), POPULATION_COUNTS)

            # Preserve counts while swapping two donors' labels.
            columns = [ANCESTRY, ANCESTRY_FACTOR]
            meta.loc[[0, len(meta) - 1], columns] = meta.loc[[len(meta) - 1, 0], columns].to_numpy()
            meta.to_csv(metadata, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "disagree with samples.csv"):
                prepare_population(cohort, metadata)

    def test_population_rejects_sdrf_conflicts_even_when_cohort_counts_agree(self):
        with TemporaryDirectory() as directory:
            cohort, metadata, meta = population_inputs(Path(directory))
            conflicting = meta.copy()
            finnish = conflicting.index[conflicting[ANCESTRY].eq("Finnish")][0]
            conflicting.loc[[0, finnish], ANCESTRY] = conflicting.loc[[finnish, 0], ANCESTRY].to_numpy()
            conflicting.to_csv(metadata, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "Conflicting SDRF ancestry"):
                prepare_population(cohort, metadata)

            for column in ("Source Name", "Factor Value[individual]"):
                with self.subTest(column=column):
                    conflicting = meta.copy()
                    conflicting.loc[0, column] = conflicting.loc[1, INDIVIDUAL]
                    conflicting.to_csv(metadata, sep="\t", index=False)
                    with self.assertRaisesRegex(ValueError, "Conflicting SDRF donor"):
                        prepare_population(cohort, metadata)

    def test_missing_training_record_is_not_reclassified_as_test(self):
        groups = ["random_split"] * 200 + ["yri_split"] * 200 + ["unseen"] * 670
        genes = pd.DataFrame({
            "gene_id": [f"gene-{i}" for i in range(len(groups))],
            "author_gene_name": [f"symbol-{i}" for i in range(len(groups))],
            "gene_group": groups,
        })
        cohort = pd.DataFrame({
            "donor_id": [f"donor-{i}" for i in range(421)],
            "population": ["Non-YRI"] * 344 + ["YRI"] * 77,
        })
        seen = genes.loc[genes["gene_group"].ne("unseen"), ["author_gene_name"]]
        train = seen.merge(cohort.iloc[:327][["donor_id"]], how="cross").assign(split="train")
        validation = seen.merge(
            cohort.iloc[327:344][["donor_id"]], how="cross",
        ).assign(split="val")

        valid = recover_splits(genes, cohort, train, validation)
        self.assertEqual(len(valid), 450_470)
        self.assertEqual(train.iloc[0]["author_gene_name"], "symbol-0")
        with self.assertRaisesRegex(ValueError, "327 train donors"):
            recover_splits(genes, cohort, train.iloc[1:], validation)

    def test_old_hdf5_is_rejected_after_window_coordinates_change(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            window_path = root / "windows.tsv"
            windows = pd.DataFrame({
                "gene_id": ["gene-0"],
                "chrom": ["1"],
                "window_start_0based": [100],
                "window_end_0based_exclusive": [100 + SEQUENCE_LENGTH],
            })
            windows.to_csv(window_path, sep="\t", index=False)
            labels_path = root / "labels.tsv"
            pd.DataFrame({
                "gene_id": ["gene-0"],
                "donor_id": ["donor-0"],
                "group": ["random_split"],
                "split": ["val"],
                "Y": [1.0],
                "Z": [0.5],
                "P": [25.0],
            }).to_csv(labels_path, sep="\t", index=False)

            with h5py.File(root / "chr1.h5", "w") as handle:
                handle.attrs.update({
                    "window_sha256": sha256(window_path),
                    "complete": True,
                    "labels_complete": True,
                    "orientation": "genomic_forward",
                    "variants_applied": "SNVs_only",
                })
                string_dtype = h5py.string_dtype()
                handle.create_dataset("gene_ids", data=["gene-0"], dtype=string_dtype)
                handle.create_dataset("donor_ids", data=["donor-0"], dtype=string_dtype)
                handle.create_dataset("seqs", shape=(1, 2, SEQUENCE_LENGTH), dtype=np.uint8)
                handle["Y"] = np.array([1.0], dtype=np.float32)
                handle["Z"] = np.array([0.5], dtype=np.float32)
                handle["P"] = np.array([25.0], dtype=np.float64)

            valid = assemble_manifest(window_path, labels_path, root)
            self.assertEqual(valid.loc[0, "sequence_file"], "chr1.h5")
            self.assertEqual(int(valid.loc[0, "sequence_row"]), 0)

            windows[["window_start_0based", "window_end_0based_exclusive"]] += 1
            windows.to_csv(window_path, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "Window table mismatch"):
                assemble_manifest(window_path, labels_path, root)


if __name__ == "__main__":
    unittest.main()
