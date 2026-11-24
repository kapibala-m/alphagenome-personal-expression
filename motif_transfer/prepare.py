"""Recover NB19's donor split, synthetic targets, and known-feature controls."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_preparation._tables import PAIR_COLUMNS, SEQUENCE_LENGTH, sha256, staged_output, write_tsv
from data_preparation.build_haplotypes import run_command
from data_preparation.prepare_population import validate_population
from expression.validation import nb15_pearson
from .data import (
    COUNT_BP, COUNT_END, COUNT_START, MOTIF, WORLDS, HaplotypeStore, count_motif, validate_splits,
)


def split_donors(population):
    pool = validate_population(population)
    selected = []
    for split, size, seed in (("train", 96, 42), ("val", 32, 43), ("test", 64, 44)):
        chosen, pool = train_test_split(pool, train_size=size, stratify=pool["population"], random_state=seed)
        selected.append(chosen.assign(donor_split=split))
    return pd.concat([*selected, pool.assign(donor_split="unused")]).sort_values("donor_id").reset_index(drop=True)


def load_sequence_index(manifest, windows, donors):
    records = pd.read_csv(
        manifest, sep="\t", usecols=[*PAIR_COLUMNS, "group", "sequence_file", "sequence_row"],
        dtype={"gene_id": str, "donor_id": str, "sequence_row": "int64"},
    )
    records["locus_set"] = records["group"].map({"random_split": "seen", "yri_split": "seen", "unseen": "unseen"})
    records["chrom"] = records["gene_id"].map(windows["chrom"])
    if (
        records.isna().any().any() or records.duplicated(PAIR_COLUMNS).any()
        or not records["donor_id"].isin(donors["donor_id"]).all()
        or not records.groupby("gene_id").size().eq(421).all()
    ):
        raise ValueError("Expected one NB08 sequence row per donor and locus.")
    loci = records[["gene_id", "locus_set", "chrom"]].drop_duplicates()
    if (
        not loci["gene_id"].is_unique
        or loci["locus_set"].value_counts().to_dict() != {"seen": 400, "unseen": 670}
        or loci[["locus_set", "chrom"]].drop_duplicates()["chrom"].duplicated().any()
    ):
        raise ValueError("Expected 400 seen and 670 unseen loci on disjoint chromosomes.")
    return records.sort_values(["locus_set", "gene_id", "donor_id"])


def collect_features(records, windows, donor_split, store, fasta):
    donors = donor_split.loc[donor_split["donor_split"].ne("unused")]
    train_ids = donors.loc[donors["donor_split"].eq("train"), "donor_id"]
    loci = records[["gene_id", "locus_set", "chrom"]].drop_duplicates()
    grouped = records.groupby("gene_id", sort=False)
    rng = np.random.default_rng(42)
    selected, features = [], []
    for locus_set, wanted in (("seen", 32), ("unseen", 16)):
        pool = loci.loc[loci["locus_set"].eq(locus_set)]
        pools = [rng.permutation(part["gene_id"]) for _, part in pool.groupby("chrom", sort=True)]
        chosen = 0
        for gene in (gene for row in zip_longest(*pools) for gene in row if gene is not None):
            window = windows.loc[gene]
            gene_rows = grouped.get_group(gene).set_index("donor_id", drop=False)
            train_rows = gene_rows.loc[train_ids]
            region = slice(COUNT_START, COUNT_END)
            training_counts = [count_motif(store.read(row, region)) for row in train_rows.itertuples(index=False)]
            frequencies = np.unique(training_counts, return_counts=True)[1]
            nonmodal = len(train_ids) - int(frequencies.max())
            if nonmodal < 8:
                continue

            start = int(window["window_start_0based"]) + COUNT_START
            interval = f"{window['chrom']}:{start + 1}-{start + COUNT_BP}"
            reference = "".join(run_command(["samtools", "faidx", str(fasta), interval]).splitlines()[1:]).upper()
            if len(reference) != COUNT_BP:
                raise ValueError(f"Unexpected reference length for {gene} ({interval}).")
            reference_count = sum(reference.startswith(MOTIF, i) for i in range(COUNT_BP - len(MOTIF) + 1))

            heldout = donors.loc[donors["donor_split"].ne("train"), "donor_id"]
            heldout_rows = gene_rows.loc[heldout]
            heldout_counts = [count_motif(store.read(row, region)) for row in heldout_rows.itertuples(index=False)]
            counts = pd.Series([*training_counts, *heldout_counts], index=[*train_ids, *heldout])
            part = gene_rows.loc[donors["donor_id"]].reset_index(drop=True)
            part["motif_delta"] = part["donor_id"].map(counts) - reference_count
            features.append(part.merge(donors, on="donor_id", validate="many_to_one"))
            selected.append({
                "gene_id": gene, "locus_set": locus_set, "chrom": window["chrom"],
                "nonmodal_train": nonmodal, "training_variance": float(np.var(training_counts)),
                "reference_count": reference_count,
            })
            chosen += 1
            if chosen == wanted:
                break
        if chosen != wanted:
            raise ValueError(f"Only {chosen} of {wanted} NB19 {locus_set} loci passed training-donor screening.")
    return pd.concat(features, ignore_index=True), pd.DataFrame(selected)


def make_targets(features, selected):
    selected = selected.sort_values(["locus_set", "gene_id"]).reset_index(drop=True)
    seen_train = features.loc[features["locus_set"].eq("seen") & features["donor_split"].eq("train")]
    variance = seen_train.groupby("gene_id")["motif_delta"].var(ddof=0)
    np.testing.assert_allclose(
        variance, selected.set_index("gene_id").loc[variance.index, "training_variance"], rtol=1e-10, atol=1e-12,
    )
    scale = float(np.sqrt(variance.mean()))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The seen training rows must give a positive motif scale.")
    rng = np.random.default_rng(2718)
    selected["effect_sign"] = 0
    for _, indices in selected.groupby("locus_set").groups.items():
        signs = np.tile([-1, 1], len(indices) // 2)
        rng.shuffle(signs)
        selected.loc[indices, "effect_sign"] = signs

    manifest = features.loc[features["locus_set"].eq("seen") | features["donor_split"].eq("test")].copy()
    manifest["target_shared"] = manifest["motif_delta"] / scale
    manifest["target_locus_specific"] = manifest["target_shared"] * manifest["gene_id"].map(
        selected.set_index("gene_id")["effect_sign"]
    )
    manifest["split"] = manifest["donor_split"].replace({"test": "seen_test"})
    manifest.loc[manifest["locus_set"].eq("unseen"), "split"] = "unseen_test"
    manifest = manifest.drop(columns="group").sort_values(["split", "gene_id", "donor_id"]).reset_index(drop=True)
    validate_splits(manifest)
    return manifest, selected, scale


def linear_fit(part, target):
    design = np.column_stack((np.ones(len(part)), part["motif_delta"]))
    return np.linalg.lstsq(design, part[target], rcond=None)[0]


def known_feature_controls(records):
    training = records.loc[records["split"].eq("train")]
    rows = []
    for world in WORLDS:
        target = f"target_{world}"
        shared_fit = linear_fit(training, target)
        gene_fits = {gene: linear_fit(part, target) for gene, part in training.groupby("gene_id")}
        for (split, gene), part in records.loc[records["split"].ne("train")].groupby(["split", "gene_id"]):
            fits = {"shared_feature": shared_fit}
            if gene in gene_fits:
                fits["gene_specific_feature"] = gene_fits[gene]
            y = part[target].to_numpy()
            zero_mse = float(2 * np.sum((y - y.mean()) ** 2) / (len(y) - 1))
            for readout, (intercept, slope) in fits.items():
                prediction = intercept + slope * part["motif_delta"].to_numpy()
                error = prediction - y
                _, score = nb15_pearson(y, prediction)
                rows.append({
                    "world": world, "readout": readout, "split": split, "gene_id": gene,
                    "pearson_score": score, "zero_all_pairs_mse": zero_mse,
                    "all_pairs_mse": float(2 * np.sum((error - error.mean()) ** 2) / (len(y) - 1)),
                })
    summary = pd.DataFrame(rows).groupby(["world", "readout", "split"], as_index=False).agg(
        genes=("gene_id", "size"), variable_target_genes=("pearson_score", "count"),
        mean_pearson_score=("pearson_score", "mean"), all_pairs_mse=("all_pairs_mse", "mean"),
        zero_all_pairs_mse=("zero_all_pairs_mse", "mean"),
    )
    summary["pair_skill"] = 1 - summary["all_pairs_mse"] / summary["zero_all_pairs_mse"]
    exact = summary["world"].eq("shared") | summary["readout"].eq("gene_specific_feature")
    if not summary.loc[exact, "all_pairs_mse"].lt(1e-10).all():
        raise ValueError("The known-feature readouts did not recover the synthetic targets.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-manifest", "donor-population", "windows", "haplotypes-dir", "fasta", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    population = pd.read_csv(args.donor_population, sep="\t", usecols=["donor_id", "population"], dtype=str)
    donors = split_donors(population)
    windows = pd.read_csv(args.windows, sep="\t", dtype={"gene_id": str, "chrom": str})
    windows = windows.set_index("gene_id", verify_integrity=True)
    lengths = windows["window_end_0based_exclusive"] - windows["window_start_0based"]
    if not lengths.eq(SEQUENCE_LENGTH).all():
        raise ValueError("Expected the original NB08 sequence windows.")
    records = load_sequence_index(args.dataset_manifest, windows, donors)
    windows_digest = sha256(args.windows)
    with HaplotypeStore(args.haplotypes_dir, windows_digest) as store:
        features, selected = collect_features(records, windows, donors, store, args.fasta)
    manifest, selected, scale = make_targets(features, selected)
    oracle = known_feature_controls(manifest)

    target_path = args.output / "manifest.tsv.gz"
    write_tsv(donors, args.output / "donor_split.tsv")
    write_tsv(selected, args.output / "selected_genes.tsv")
    write_tsv(manifest, target_path)
    write_tsv(oracle, args.output / "oracle_summary.tsv")
    filenames = sorted(manifest["sequence_file"].unique())
    protocol = {
        "motif": MOTIF, "count_bp": COUNT_BP, "global_training_scale": scale,
        "manifest_sha256": sha256(target_path), "windows_sha256": windows_digest,
        "haplotypes_sha256": {filename: store.digests[filename] for filename in filenames},
        "dataset_manifest_sha256": sha256(args.dataset_manifest),
        "donor_split_sha256": sha256(args.output / "donor_split.tsv"),
    }
    with staged_output(args.output / "target_protocol.json", allow_identical=True) as path:
        path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest):,} synthetic target rows. Training-only scale: {scale:.6f}.")


if __name__ == "__main__":
    main()
