"""Recompute the NB15 validation correlation comparison on identical donor records."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation._tables import PAIR_COLUMNS, sha256, write_tsv

from .prepare_manifest import read_full400_manifest
from .validation import BEST_VALIDATION_FILE, nb15_pearson


RECORD_KEYS = ["group", *PAIR_COLUMNS]
RIDGE_MODEL = "ridge_maf05"
ELASTICNET_MODEL = "elasticnet_maf05"
RIDGE_INPUT_COLUMNS = {"manifest_sha256": "manifest", "windows_sha256": "windows"}


def check_best_validation(path, table, model):
    checkpoint = path.with_name("best.pt")
    metadata_path = path.with_name(BEST_VALIDATION_FILE)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    open_predictions = gzip.open if path.suffix == ".gz" else open
    with open_predictions(path, "rb") as handle:
        predictions_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if (
        metadata.get("model") != model
        or not table["checkpoint_update"].eq(metadata.get("update")).all()
        or not checkpoint.is_file()
        or metadata.get("checkpoint_sha256") != sha256(checkpoint)
        or metadata.get("predictions_sha256") != predictions_digest
    ):
        raise ValueError(f"{model} best checkpoint and predictions do not match. Resume the run to restore them.")
    return metadata


def align_prediction_table(table, observed, model):
    table = table.set_index(RECORD_KEYS)
    if (
        not table.index.is_unique
        or len(table) != len(observed)
        or not table.index.isin(observed.index).all()
    ):
        raise ValueError(f"{model} does not cover the exact evaluation gene–donor records.")
    table = table.reindex(observed.index)
    if not np.isfinite(table[["z", "prediction"]].to_numpy()).all():
        raise ValueError(f"{model} has nonfinite predictions or labels.")
    if not np.allclose(table["z"], observed, rtol=0, atol=1e-6):
        raise ValueError(f"{model} labels differ from the evaluation manifest.")
    return table["prediction"]


def read_aligned_predictions(path, observed, model):
    required = {*RECORD_KEYS, "z", "prediction"}
    linear = model in {RIDGE_MODEL, ELASTICNET_MODEL}
    metadata = None
    if linear:
        required.add("model")
    columns = required | {"model", "checkpoint_update", "checkpoint_kind", *RIDGE_INPUT_COLUMNS}
    table = pd.read_csv(
        path, sep="\t", usecols=lambda column: column in columns,
        dtype={**dict.fromkeys([*RECORD_KEYS, *RIDGE_INPUT_COLUMNS], str), "z": float, "prediction": float},
        float_precision="round_trip",
    )
    if not required.issubset(table.columns):
        raise ValueError(f"{model} prediction file is missing required columns.")
    if linear:
        table = table.loc[table["model"].eq(model)]
        if model == RIDGE_MODEL and any(column in table for column in RIDGE_INPUT_COLUMNS):
            if not set(RIDGE_INPUT_COLUMNS).issubset(table.columns):
                raise ValueError("Ridge predictions are missing a manifest or window digest.")
            inputs = table[list(RIDGE_INPUT_COLUMNS)].drop_duplicates()
            if len(inputs) != 1 or inputs.isna().to_numpy().any():
                raise ValueError("Ridge predictions contain inconsistent training inputs.")
            metadata = {"training_inputs": inputs.rename(columns=RIDGE_INPUT_COLUMNS).iloc[0].to_dict()}
    else:
        if "model" in table and not table["model"].eq(model).all():
            raise ValueError(f"Expected {model} predictions in {path}.")
        # Older tagged exports omit the kind. Verify them against the best checkpoint.
        kind = "best" if "checkpoint_update" in table else None
        if "checkpoint_kind" in table:
            kinds = table["checkpoint_kind"].unique()
            if (
                len(kinds) != 1 or kinds[0] not in {"best", "last"}
                or not {"model", "checkpoint_update"}.issubset(table.columns)
            ):
                raise ValueError(f"{model} prediction file has invalid checkpoint tags.")
            kind = kinds[0]
        if kind == "best":
            metadata = check_best_validation(path, table, model)
    return align_prediction_table(table, observed, model), metadata


def aligned_predictions(path, observed, model):
    return read_aligned_predictions(path, observed, model)[0]


def check_training_sources(head, lora, label):
    for field, name in (("manifest", "full400_manifest"), ("weights", "weights"), ("windows", "windows")):
        digest = head.get(field)
        if not digest or digest != lora.get(field):
            raise ValueError(f"The {label} {name} differs between Head and LoRA or is missing.")
    if head.get("haplotypes") != lora.get("haplotypes"):
        raise ValueError(f"The {label} training HDF5 differs between Head and LoRA.")


def summarize_validation(records, predictions, *, manifest_digest=None):
    observed = records.loc[records["split"].eq("val")].set_index(RECORD_KEYS)["Z"]
    tables = {model: read_aligned_predictions(path, observed, model)
              for model, path in predictions.items()}
    sources = {model: metadata["training_inputs"] for model, (_, metadata) in tables.items()
               if metadata is not None and "training_inputs" in metadata}
    if "head" in sources and "lora" in sources:
        check_training_sources(sources["head"], sources["lora"], "Full400 validation")
    if manifest_digest is not None:
        for model, source in sources.items():
            if source.get("manifest") != manifest_digest:
                raise ValueError(f"The {model} training manifest differs from the scoring Full400 manifest.")
    if RIDGE_MODEL in sources:
        ridge = sources[RIDGE_MODEL]
        for model in ("head", "lora"):
            if model in sources and any(sources[model].get(name) != digest for name, digest in ridge.items()):
                raise ValueError(f"Ridge training manifest or windows differ from {model}.")

    rows = []
    for model, (prediction, _) in tables.items():
        aligned = pd.DataFrame({"z": observed, "prediction": prediction})
        for (group, _), gene in aligned.groupby(level=["group", "gene_id"]):
            y = gene["z"].to_numpy(dtype=float)
            p = gene["prediction"].to_numpy(dtype=float)
            _, score = nb15_pearson(y, p)
            rows.append({
                "model": model, "group": group, "donors": len(y), "pearson_score": score,
            })

    return pd.DataFrame(rows).groupby(["group", "model"], as_index=False).agg(
        genes=("donors", "size"),
        validation_records=("donors", "sum"),
        scored_genes=("pearson_score", "count"),
        mean_pearson=("pearson_score", "mean"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--lora", required=True, type=Path)
    parser.add_argument("--ridge", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    summary = summarize_validation(
        read_full400_manifest(args.manifest),
        {"head": args.head, "lora": args.lora, RIDGE_MODEL: args.ridge},
        manifest_digest=sha256(args.manifest),
    )
    write_tsv(summary, args.output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
