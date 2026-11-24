"""Replay frozen Full400 checkpoints on the NB15 unseen670 test set."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
import pandas as pd

from data_preparation._tables import sha256, staged_output, write_tsv
from data_preparation.haplotypes import HaplotypeStore
from data_preparation.prepare_population import read_population
from src.geuvadis_dataset import GeuvadisDataset
from .compare_validation import RECORD_KEYS, align_prediction_table, aligned_predictions
from .inference import predict, restore_parameters
from .prepare_manifest import read_full400_manifest, read_gene_chromosomes, read_unseen_manifest, unseen_cohorts
from .train import make_model
from .validation import BEST_VALIDATION_FILE, nb15_pearson


NB14_WEIGHTS = "8aa6adb4cf1e6a967c0ee225e2cd16d2719f2df3c0f5e8d4c3c40b7452f1b6fe"
PREDICTION_COLUMNS = [*RECORD_KEYS, "model", "checkpoint_update", "population", "z", "prediction"]
CACHE_COLUMNS = [*PREDICTION_COLUMNS, "protocol_sha256"]


def check_locus_holdout(full400, unseen, chromosomes):
    seen = full400.loc[full400["split"].eq("train"), "gene_id"]
    test = unseen["gene_id"]
    seen_chrom, test_chrom = seen.map(chromosomes), test.map(chromosomes)
    if seen_chrom.isna().any() or test_chrom.isna().any():
        raise ValueError("The window table lacks Full400 or unseen670 chromosomes.")
    if set(seen) & set(test) or set(seen_chrom) & set(test_chrom):
        raise ValueError("NB15 test genes must be on chromosomes held out from Full400 fine-tuning.")


def gene_metrics(predictions):
    rows = []
    for gene, frame in predictions.groupby("gene_id", sort=True):
        for cohort, subset in unseen_cohorts(frame):
            y = subset["z"].to_numpy(dtype=float)
            p = subset["prediction"].to_numpy(dtype=float)
            r, score = nb15_pearson(y, p)
            error = p - y
            factor = 2 * len(y) / (len(y) - 1)
            rows.append({
                "model": frame["model"].iloc[0], "cohort": cohort, "gene_id": gene, "n_donors": len(y),
                "pearson": r, "pearson_score": score, "prediction_constant": np.ptp(p) < 1e-12,
                "single_mse": float(np.mean(error ** 2)), "centered_mse": float(error.var()),
                "mean_bias": float(error.mean()), "all_pairs_mse": factor * error.var(),
                "zero_single_mse": float(np.mean(y ** 2)), "zero_all_pairs_mse": factor * y.var(),
            })
    return pd.DataFrame(rows)


def predict_records(model, records, haplotypes_dir, batch_size, *, haplotype_store=None):
    genes = records["gene_id"].unique()
    dataset = GeuvadisDataset(
        records, haplotypes_dir, dict(zip(genes, genes)), split=records["split"].iloc[0], augment=False,
        haplotype_store=haplotype_store,
    )
    try:
        return predict(model, dataset, batch_size)
    finally:
        dataset.close()


def checkpoint_protocol(args, paths):
    # Only the explicitly requested original NB14 payload requires the full training pickle.
    with paths["checkpoint"].open("rb") as handle:
        checkpoint = torch.load(handle, map_location="cpu", weights_only=not args.archived_nb14)
        handle.seek(0)
        checkpoint_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    config, update = checkpoint["config"], checkpoint["update"]
    digests = {"checkpoint": checkpoint_digest}
    digests.update({name: sha256(path) for name, path in paths.items() if name != "checkpoint"})
    if config["mode"] != args.mode or config["manifest_sha256"] != digests["full400_manifest"]:
        raise ValueError("The checkpoint mode or Full400 manifest does not match evaluation.")
    if args.archived_nb14:
        if config["seed"] != 42 or update != 20000 or digests["weights"] != NB14_WEIGHTS:
            raise ValueError("Expected the original NB14 seed-42 checkpoint and pretrained weights.")
    else:
        metadata = json.loads((args.run_dir / BEST_VALIDATION_FILE).read_text(encoding="utf-8"))
        if (
            metadata.get("model") != args.mode or metadata.get("update") != update
            or metadata.get("checkpoint_sha256") != digests["checkpoint"]
            or metadata.get("predictions_sha256") != digests["validation_predictions"]
            or config["windows_sha256"] != digests["windows"]
            or config["pretrained_weights_sha256"] != digests["weights"]
        ):
            raise ValueError("The best checkpoint and Full400 validation artifacts do not match.")
    return checkpoint, {
        "mode": args.mode, "checkpoint_update": update, "input_sha256": digests,
        "training_haplotypes_sha256": config.get("haplotypes_sha256"),
        "batch_size": args.batch_size, "device": str(args.device),
    }


def write_protocol(protocol, path):
    with staged_output(path, allow_identical=True) as partial:
        partial.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def read_cached_gene(path, protocol_digest):
    predictions = pd.read_csv(
        path, sep="\t", dtype=dict.fromkeys([*RECORD_KEYS, "population", "model", "protocol_sha256"], str),
        float_precision="round_trip",
    )
    if (
        predictions.empty or "protocol_sha256" not in predictions
        or not predictions["protocol_sha256"].eq(protocol_digest).all()
    ):
        raise ValueError(f"Cached gene predictions at {path} do not match this evaluation protocol.")
    return predictions


def finalize(output, records, files, protocol, protocol_digest):
    predictions = pd.concat([read_cached_gene(path, protocol_digest) for path in files], ignore_index=True)
    if (
        not predictions["model"].eq(protocol["mode"]).all()
        or not predictions["checkpoint_update"].eq(protocol["checkpoint_update"]).all()
    ):
        raise ValueError("A cached test prediction has the wrong checkpoint tags.")
    observed = records.set_index(RECORD_KEYS)["Z"]
    align_prediction_table(predictions, observed, protocol["mode"])
    populations = records.drop_duplicates("donor_id").set_index("donor_id")["population"]
    if not predictions["population"].eq(predictions["donor_id"].map(populations)).all():
        raise ValueError("A cached test prediction has the wrong donor population.")
    metrics = gene_metrics(predictions)
    summary = metrics.groupby(["model", "cohort"], as_index=False).agg(
        genes=("gene_id", "size"), scored_genes=("pearson_score", "count"),
        valid_r_genes=("pearson", "count"), mean_pearson=("pearson_score", "mean"),
        median_pearson=("pearson_score", "median"), constant_prediction_genes=("prediction_constant", "sum"),
        all_pairs_mse=("all_pairs_mse", "mean"), single_mse=("single_mse", "mean"),
    )
    prediction_path = output / "test_predictions.tsv.gz"
    write_tsv(predictions[PREDICTION_COLUMNS], prediction_path)
    write_tsv(metrics, output / "gene_metrics.tsv")
    write_tsv(summary, output / "summary.tsv")
    write_protocol({**protocol, "predictions_sha256": sha256(prediction_path)}, output / "evaluation.json")
    print(summary.to_string(index=False))


def run(args):
    paths = {
        "checkpoint": args.run_dir / "best.pt", "validation_predictions": args.run_dir / "best_val_predictions.tsv",
        "full400_manifest": args.full400_manifest, "dataset_manifest": args.dataset_manifest,
        "windows": args.windows, "weights": args.weights, "population": args.donor_population,
    }
    full400 = read_full400_manifest(args.full400_manifest)
    records = read_unseen_manifest(args.dataset_manifest)
    check_locus_holdout(full400, records, read_gene_chromosomes(args.windows))
    records["population"] = records["donor_id"].map(read_population(args.donor_population))
    if records["population"].isna().any():
        raise ValueError("The population table is missing unseen670 donors.")

    validation = full400.loc[full400["split"].eq("val")].sort_values(RECORD_KEYS)
    chosen = validation[["group", "gene_id"]].drop_duplicates().groupby("group", sort=False).head(2)
    replay = validation.loc[validation["gene_id"].isin(chosen["gene_id"])]
    reference = aligned_predictions(paths["validation_predictions"], validation.set_index(RECORD_KEYS)["Z"], args.mode)
    checkpoint, protocol = checkpoint_protocol(args, paths)
    windows_digest = protocol["input_sha256"]["windows"]
    filenames = sorted(set(records["sequence_file"]) | set(replay["sequence_file"]))
    source = Path(__file__).resolve().parent
    source_paths = [
        *(source / name for name in ("evaluate_unseen.py", "inference.py", "compare_validation.py", "prepare_manifest.py",
                                     "train.py", "validation.py")),
        *(source.parent / "src" / name for name in ("geuvadis_dataset.py", "nb11_pairwise_model.py", "nb11_lora_model.py")),
        *(source.parent / "data_preparation" / name for name in ("_tables.py", "haplotypes.py", "prepare_population.py")),
    ]
    protocol["source_sha256"] = {path.relative_to(source.parent).as_posix(): sha256(path) for path in source_paths}

    groups = list(records.groupby("gene_id", sort=True))
    files = [args.output / "genes" / f"{i:04d}.tsv" for i in range(len(groups))]
    protocol_path = args.output / "protocol.json"
    with HaplotypeStore(args.haplotypes_dir, windows_digest,
                        fingerprints_path=getattr(args, "haplotype_fingerprints", None)) as store:
        for filename in filenames:
            store.open(filename)
        protocol["haplotypes_sha256"] = dict(store.digests)
        protocol_digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest()
        has_cache = any(path.is_file() for path in files)
        if protocol_path.exists():
            if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
                raise ValueError("The cached unseen670 run uses different inputs or settings.")
        elif has_cache:
            raise ValueError("The cached unseen670 predictions lack their evaluation protocol.")
        pending = []
        for index in range(args.shard, len(groups), args.shards):
            if files[index].is_file():
                read_cached_gene(files[index], protocol_digest)
            else:
                pending.append(index)
        if pending:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            config = checkpoint["config"]
            model = restore_parameters(
                make_model(SimpleNamespace(weights=args.weights, mode=args.mode, seed=config["seed"]), args.device),
                checkpoint,
            )
            del checkpoint
            reproduced = predict_records(model, replay, args.haplotypes_dir, args.batch_size, haplotype_store=store)
            store.verify_unchanged(filenames)
            original = reference.loc[pd.MultiIndex.from_frame(replay[RECORD_KEYS])]
            np.testing.assert_allclose(reproduced, original, rtol=1e-4, atol=1e-5)
            write_protocol(protocol, protocol_path)
            print(f"Replayed {len(replay)} saved validation predictions.", flush=True)
            for index in pending:
                gene, frame = groups[index]
                prediction = predict_records(model, frame, args.haplotypes_dir, args.batch_size, haplotype_store=store)
                store.verify_unchanged(frame["sequence_file"].unique())
                if not np.isfinite(prediction).all():
                    raise ValueError(f"Nonfinite predictions for {gene}.")
                result = frame[[*RECORD_KEYS, "population"]].assign(
                    model=args.mode, checkpoint_update=protocol["checkpoint_update"],
                    z=frame["Z"].astype(float), prediction=prediction.astype(float),
                    protocol_sha256=protocol_digest,
                )
                write_tsv(result[CACHE_COLUMNS], files[index])
                print(f"Finished {gene} ({index + 1}/{len(groups)}).", flush=True)
    if all(path.is_file() for path in files):
        finalize(args.output, records, files, protocol, protocol_digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-manifest", "full400-manifest", "windows", "haplotypes-dir", "donor-population",
                 "run-dir", "weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mode", choices=("head", "lora"), required=True)
    parser.add_argument("--haplotype-fingerprints", type=Path, help="Reuse a local HDF5 preflight on unchanged files.")
    parser.add_argument("--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--archived-nb14", action="store_true", help="Load the trusted original NB14 checkpoint format.")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.shard < args.shards:
        parser.error("Expected a positive batch size and a shard index in [0, shards).")
    run(args)


if __name__ == "__main__":
    main()
