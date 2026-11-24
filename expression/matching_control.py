"""NB16 exact population-matched permutation control for fixed predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation._tables import sha256, write_tsv
from data_preparation.prepare_population import read_population
from .compare_validation import (
    ELASTICNET_MODEL, RECORD_KEYS, RIDGE_MODEL, align_prediction_table, read_aligned_predictions,
)
from .prepare_manifest import read_full400_manifest, read_gene_chromosomes, read_unseen_manifest, unseen_cohorts


def matching_metrics(observed, predicted, population):
    y, p = np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)
    if len(y) < 2 or np.ptp(y) < 1e-12:
        raise ValueError("The NB16 matching control requires variable targets for each gene and subset.")
    yc, pc = y - y.mean(), p - p.mean()
    constant = np.ptp(p) < 1e-12
    expected_pc = pd.Series(pc).groupby(np.asarray(population)).transform("mean").to_numpy()
    observed_dot, null_dot = yc @ pc, yc @ expected_pc
    denominator = np.linalg.norm(yc) * np.linalg.norm(pc)
    observed_score = 0.0 if constant else observed_dot / denominator
    null_score = 0.0 if constant else null_dot / denominator
    mse_gain = 0.0 if constant else 2 * (observed_dot - null_dot) / len(y)
    observed_mse = np.mean((p - y) ** 2)
    return {
        "observed_score": observed_score, "matched_null_score": null_score,
        "matching_gain": observed_score - null_score, "observed_mse": observed_mse,
        "matched_null_mse": observed_mse + mse_gain, "matching_mse_gain": mse_gain,
        "prediction_constant": constant,
    }


def chromosome_summary(frame, metrics):
    grouped = frame.groupby("chrom", sort=True)
    counts, sums = grouped.size().to_numpy(), grouped[metrics].sum().to_numpy()
    n_chrom = len(counts)
    if n_chrom < 2:
        raise ValueError("The chromosome summary needs at least two chromosomes per subset.")
    draws = np.random.default_rng(42).multinomial(n_chrom, np.full(n_chrom, 1 / n_chrom), size=10000)
    resampled = (draws @ sums) / (draws @ counts)[:, None]
    lower, upper = np.quantile(resampled, [0.025, 0.975], axis=0)
    leave_one_out = (sums.sum(axis=0) - sums) / (counts.sum() - counts)[:, None]
    return pd.DataFrame({
        "metric": metrics, "genes": len(frame), "chromosomes": n_chrom,
        "estimate": frame[metrics].mean().to_numpy(), "bootstrap_p025": lower, "bootstrap_p975": upper,
        "leave_one_chr_out_min": leave_one_out.min(axis=0), "leave_one_chr_out_max": leave_one_out.max(axis=0),
    })


def aligned_unseen_predictions(path, observed, populations, model):
    metadata = json.loads(path.with_name("evaluation.json").read_text(encoding="utf-8"))
    if metadata["mode"] != model or metadata["predictions_sha256"] != sha256(path):
        raise ValueError(f"The unseen670 {model} prediction file does not match evaluation.json.")
    table = pd.read_csv(path, sep="\t", dtype=dict.fromkeys([*RECORD_KEYS, "population", "model"], str),
                        float_precision="round_trip")
    if (
        not table["model"].eq(model).all()
        or not table["checkpoint_update"].eq(metadata["checkpoint_update"]).all()
        or not table["population"].eq(table["donor_id"].map(populations)).all()
    ):
        raise ValueError(f"The unseen670 {model} checkpoint or population tags differ from the inputs.")
    return align_prediction_table(table, observed, model), metadata


def check_training_sources(head, lora, label):
    for field, name in (("manifest", "full400_manifest"), ("weights", "weights")):
        digest = head.get(field)
        if not digest or digest != lora.get(field):
            raise ValueError(f"The {label} {name} differs between Head and LoRA or is missing.")
    if head.get("haplotypes") != lora.get("haplotypes"):
        raise ValueError(f"The {label} training HDF5 differs between Head and LoRA.")


def check_unseen_sources(head, lora, manifest, windows, filenames):
    head_inputs = head.get("input_sha256", {})
    lora_inputs = lora.get("input_sha256", {})
    for name, path in (("dataset_manifest", manifest), ("windows", windows)):
        digest = sha256(path)
        if head_inputs.get(name) != digest or lora_inputs.get(name) != digest:
            raise ValueError(f"The unseen670 {name} differs between the evaluations or the scoring input.")
    sources = (
        {"manifest": inputs.get("full400_manifest"), "weights": inputs.get("weights"),
         "haplotypes": report.get("training_haplotypes_sha256")}
        for report, inputs in ((head, head_inputs), (lora, lora_inputs))
    )
    check_training_sources(*sources, label="unseen670")
    head_haplotypes = head.get("haplotypes_sha256", {})
    lora_haplotypes = lora.get("haplotypes_sha256", {})
    for filename in sorted(set(filenames)):
        digest = head_haplotypes.get(filename)
        if not digest or digest != lora_haplotypes.get(filename):
            raise ValueError(f"Unseen670 HDF5 provenance differs for {filename}.")


def score_predictions(records, predictions, evaluation):
    rows = []
    for model, prediction in predictions.items():
        frame = records.assign(prediction=prediction.to_numpy())
        for (group, gene), part in frame.groupby(["group", "gene_id"]):
            subsets = unseen_cohorts(part) if evaluation == "unseen_test" else [(group, part)]
            for subset, data in subsets:
                rows.append({
                    "evaluation": evaluation, "subset": subset, "model": model, "gene_id": gene,
                    "chrom": part["chrom"].iloc[0], "n_donors": len(data),
                    **matching_metrics(data["Z"], data["prediction"], data["population"]),
                })
    return pd.DataFrame(rows)


def summarize_matching(genes):
    summary = genes.groupby(["evaluation", "subset", "model"], as_index=False).agg(
        genes=("gene_id", "size"), mean_observed_score=("observed_score", "mean"),
        mean_matched_null_score=("matched_null_score", "mean"), mean_matching_gain=("matching_gain", "mean"),
        mean_matching_mse_gain=("matching_mse_gain", "mean"), constant_prediction_genes=("prediction_constant", "sum"),
    )
    uncertainty = [
        chromosome_summary(part, ["matching_gain", "matching_mse_gain"]).assign(
            evaluation=evaluation, subset=subset, model=model,
        )
        for (evaluation, subset, model), part in genes.groupby(["evaluation", "subset", "model"])
    ]
    wide = genes.pivot(index=["evaluation", "subset", "gene_id", "chrom"], columns="model", values="matching_gain")
    wide["lora_minus_head"] = wide["lora"] - wide["head"]
    comparisons = ["lora_minus_head"]
    if ELASTICNET_MODEL in wide:
        wide["lora_minus_elasticnet"] = wide["lora"] - wide[ELASTICNET_MODEL]
        comparisons.append("lora_minus_elasticnet")
    for (evaluation, subset), part in wide.reset_index().groupby(["evaluation", "subset"]):
        uncertainty.append(
            chromosome_summary(part, comparisons).assign(evaluation=evaluation, subset=subset, model="paired"),
        )
    return summary, pd.concat(uncertainty, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "windows", "donor-population", "head", "lora", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--evaluation", choices=("seen_val", "unseen_test"), required=True)
    parser.add_argument("--ridge", type=Path)
    parser.add_argument("--elasticnet", type=Path)
    args = parser.parse_args()
    models = {"head": args.head, "lora": args.lora}
    if args.evaluation == "seen_val":
        full400 = read_full400_manifest(args.manifest)
        records = full400.loc[full400["split"].eq("val")].copy()
        models.update({model: path for model, path in (
            (RIDGE_MODEL, args.ridge), (ELASTICNET_MODEL, args.elasticnet),
        ) if path is not None})
    else:
        if args.ridge is not None or args.elasticnet is not None:
            parser.error("NB16 unseen matching compares the two sequence models.")
        records = read_unseen_manifest(args.manifest)
    populations = read_population(args.donor_population)
    records["population"] = records["donor_id"].map(populations)
    records["chrom"] = records["gene_id"].map(read_gene_chromosomes(args.windows))
    if records[["population", "chrom"]].isna().any().any():
        raise ValueError("The matching control needs every evaluation donor population and gene chromosome.")
    observed = records.set_index(RECORD_KEYS)["Z"]
    if args.evaluation == "seen_val":
        aligned = {model: read_aligned_predictions(path, observed, model) for model, path in models.items()}
        head, lora = ((aligned[model][1] or {}).get("training_inputs", {}) for model in ("head", "lora"))
        check_training_sources(head, lora, "seen validation")
        manifest_digest, windows_digest = sha256(args.manifest), sha256(args.windows)
        if head["manifest"] != manifest_digest or any(
            source.get("windows") != windows_digest for source in (head, lora)
        ):
            raise ValueError("The seen validation checkpoints differ from the scoring manifest or windows.")
        predictions = {model: pair[0] for model, pair in aligned.items()}
    else:
        head, head_run = aligned_unseen_predictions(args.head, observed, populations, "head")
        lora, lora_run = aligned_unseen_predictions(args.lora, observed, populations, "lora")
        check_unseen_sources(head_run, lora_run, args.manifest, args.windows, records["sequence_file"])
        predictions = {"head": head, "lora": lora}
    genes = score_predictions(records, predictions, args.evaluation)
    summary, uncertainty = summarize_matching(genes)
    write_tsv(genes, args.output / "gene_matching.tsv")
    write_tsv(summary, args.output / "matching_summary.tsv")
    write_tsv(uncertainty, args.output / "chromosome_uncertainty.tsv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
