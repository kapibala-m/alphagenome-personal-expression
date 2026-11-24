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
    columns = required | {"model", "checkpoint_update", "checkpoint_kind"}
    table = pd.read_csv(
        path, sep="\t", usecols=lambda column: column in columns,
        dtype={**dict.fromkeys(RECORD_KEYS, str), "z": float, "prediction": float},
        float_precision="round_trip",
    )
    if not required.issubset(table.columns):
        raise ValueError(f"{model} prediction file is missing required columns.")
    if linear:
        table = table.loc[table["model"].eq(model)]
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


def summarize_validation(records, predictions):
    observed = records.loc[records["split"].eq("val")].set_index(RECORD_KEYS)["Z"]
    rows = []
    for model, path in predictions.items():
        prediction = aligned_predictions(path, observed, model)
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
    )
    write_tsv(summary, args.output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
