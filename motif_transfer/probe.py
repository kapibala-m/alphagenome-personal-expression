"""Score fixed NB19 checkpoints on paired in silico motif edits."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd

from data_preparation._tables import PAIR_COLUMNS, SEQUENCE_LENGTH, sha256, staged_output, write_tsv
from expression.inference import predict
from src.geuvadis_dataset import compact_to_one_hot
from .data import BIN_BP, COUNT_END, COUNT_START, PATTERN, HaplotypeStore, count_motif, read_targets
from .train import restore_best


NARROW_START = SEQUENCE_LENGTH // 2 - 5 * BIN_BP
NARROW_END = SEQUENCE_LENGTH // 2 + 5 * BIN_BP
REGIONS = {
    "central": [(NARROW_START, NARROW_END)],
    "flanking": [(COUNT_START, NARROW_START), (NARROW_END, COUNT_END)],
}


def count_change(sequence, position, alt):
    k = len(PATTERN)
    left = max(COUNT_START, position - k + 1)
    right = min(COUNT_END, position + k)
    local = sequence[left:right].copy()
    before = np.all(np.lib.stride_tricks.sliding_window_view(local, k) == PATTERN, axis=-1).sum()
    local[position - left] = alt
    after = np.all(np.lib.stride_tricks.sliding_window_view(local, k) == PATTERN, axis=-1).sum()
    return int(after - before)


def choose_pair(sequences, intervals, direction, rng):
    k = len(PATTERN)
    create = direction == "create"
    candidates = []
    for hap, sequence in enumerate(sequences):
        for left, right in intervals:
            words = np.lib.stride_tricks.sliding_window_view(sequence[left:right], k)
            distance = np.sum(words != PATTERN, axis=-1)
            for start in np.flatnonzero(distance == (1 if create else 0)):
                offsets = np.flatnonzero(words[start] != PATTERN) if create else range(k)
                for offset in offsets:
                    position = int(left + start + offset)
                    ref = int(sequence[position])
                    if ref < 4:
                        alternatives = [int(PATTERN[offset])] if create else [base for base in range(4) if base != ref]
                        candidates.extend((hap, position, ref, alt, left, right) for alt in alternatives)
    for index in rng.permutation(len(candidates)):
        hap, position, ref, alt, left, right = candidates[index]
        sequence = sequences[hap]
        if count_change(sequence, position, alt) != (1 if create else -1):
            continue
        controls = np.flatnonzero(sequence[left:right] == ref) + left
        controls = controls[np.argsort(np.abs(controls - position), kind="stable")]
        for control in controls:
            if abs(control - position) >= k and count_change(sequence, int(control), alt) == 0:
                return hap, position, int(control), ref, alt
    return None


def make_panel(records, store, scale):
    test = records.loc[records["split"].isin(["seen_test", "unseen_test"])]
    sources = test.sort_values(["gene_id", "donor_id"]).groupby("gene_id").head(1)
    rng = np.random.default_rng(2301)
    panel, backgrounds = [], {}
    for row in sources.itertuples(index=False):
        sequences = store.read(row)
        backgrounds[row.gene_id] = sequences
        original = count_motif(sequences[:, COUNT_START:COUNT_END])
        common = {
            "gene_id": row.gene_id, "donor_id": row.donor_id, "chrom": row.chrom, "locus_set": row.locus_set,
            "background_sha256": hashlib.sha256(sequences.tobytes()).hexdigest(),
        }
        panel.append({
            **common, "role": "baseline", "region": "baseline", "direction": "none",
            "haplotype": -1, "position_0based": -1, "ref_code": -1, "alt_code": -1, "true_effect": 0.0,
        })
        for region, intervals in REGIONS.items():
            for direction in ("create", "destroy"):
                pair = choose_pair(sequences, intervals, direction, rng)
                if pair is None:
                    continue
                hap, active, neutral, ref, alt = pair
                for role, position in (("active", active), ("neutral", neutral)):
                    edited = sequences[:, COUNT_START:COUNT_END].copy()
                    edited[hap, position - COUNT_START] = alt
                    delta = count_motif(edited) - original
                    expected = (0.5 if direction == "create" else -0.5) if role == "active" else 0.0
                    if delta != expected:
                        raise ValueError(f"Unexpected motif count change in the NB19 panel for {row.gene_id}.")
                    panel.append({
                        **common, "role": role, "region": region, "direction": direction,
                        "haplotype": hap, "position_0based": position, "ref_code": ref, "alt_code": alt,
                        "true_effect": delta / scale,
                    })
    return pd.DataFrame(panel), backgrounds


class EditDataset(Dataset):
    def __init__(self, panel, backgrounds):
        self.rows = list(panel.itertuples(index=False))
        self.backgrounds = backgrounds

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sequence = self.backgrounds[row.gene_id].copy()
        if row.role != "baseline":
            if sequence[row.haplotype, row.position_0based] != row.ref_code:
                raise ValueError(f"NB19 edit reference mismatch for {row.gene_id}.")
            sequence[row.haplotype, row.position_0based] = row.alt_code
        return {"seq": compact_to_one_hot(sequence)}


def summarize_responses(predictions):
    baseline = predictions.loc[predictions["role"].eq("baseline"), [*PAIR_COLUMNS, "prediction"]]
    baseline = baseline.rename(columns={"prediction": "baseline_prediction"})
    effects = predictions.loc[predictions["role"].ne("baseline")].merge(
        baseline, on=PAIR_COLUMNS, validate="many_to_one",
    )
    effects["predicted_effect"] = effects["prediction"] - effects["baseline_prediction"]
    keys = ["locus_set", "gene_id", "region", "direction"]
    contrasts = effects.pivot(index=keys, columns="role", values="predicted_effect").reset_index()
    truth = effects.loc[effects["role"].eq("active"), [*keys, "true_effect"]]
    contrasts = contrasts.merge(truth, on=keys, validate="one_to_one")
    contrasts["active_response_ratio"] = contrasts["active"] / contrasts["true_effect"]
    contrasts["neutral_response_ratio"] = contrasts["neutral"] / contrasts["true_effect"]
    contrasts["matched_response_ratio"] = (contrasts["active"] - contrasts["neutral"]) / contrasts["true_effect"]
    paired = contrasts.groupby(["locus_set", "gene_id", "direction"])["region"].transform("nunique").eq(2)
    return contrasts.loc[paired].groupby(["locus_set", "direction", "region"], as_index=False).agg(
        genes=("gene_id", "nunique"), mean_active_response=("active_response_ratio", "mean"),
        mean_neutral_response=("neutral_response_ratio", "mean"),
        mean_matched_response=("matched_response_ratio", "mean"),
        median_matched_response=("matched_response_ratio", "median"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets-dir", "windows", "haplotypes-dir", "weights", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    records, protocol = read_targets(args.targets_dir, args.windows)
    report = json.loads((args.run / "evaluation.json").read_text(encoding="utf-8"))
    evaluation = args.run / "evaluation_predictions.tsv.gz"
    if sha256(evaluation) != report["evaluation_predictions_sha256"]:
        raise ValueError("The NB19 evaluation predictions differ from the completed run.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with HaplotypeStore(
        args.haplotypes_dir, protocol["windows_sha256"], protocol["haplotypes_sha256"],
    ) as store:
        model, config, update, checkpoint_digest = restore_best(
            args.run, args.weights, args.targets_dir, args.windows, torch.device(args.device),
        )
        if config["world"] != "shared" or checkpoint_digest != report["best_checkpoint_sha256"]:
            raise ValueError("The edit probe needs the completed shared-target best checkpoint.")
        panel, backgrounds = make_panel(records, store, protocol["global_training_scale"])
    baseline = panel["role"].eq("baseline")
    if baseline.all():
        raise ValueError("No matched NB19 edits were available on the test backgrounds.")
    panel_digest = hashlib.sha256(panel.to_csv(sep="\t", index=False).encode()).hexdigest()
    original = panel.loc[baseline, PAIR_COLUMNS].copy()
    original["reproduced"] = predict(model, EditDataset(panel.loc[baseline], backgrounds))
    prior = pd.read_csv(evaluation, sep="\t", dtype={key: str for key in PAIR_COLUMNS}, float_precision="round_trip")
    check = original.merge(prior[[*PAIR_COLUMNS, "prediction"]], on=PAIR_COLUMNS, how="left", validate="one_to_one")
    if not np.isfinite(check[["reproduced", "prediction"]].to_numpy()).all():
        raise ValueError("The NB19 backgrounds lack matching test predictions.")
    np.testing.assert_allclose(check["reproduced"], check["prediction"], rtol=1e-4, atol=1e-5)

    panel.loc[baseline, "prediction"] = original["reproduced"].to_numpy()
    panel.loc[~baseline, "prediction"] = predict(model, EditDataset(panel.loc[~baseline], backgrounds))
    if not np.isfinite(panel["prediction"]).all():
        raise ValueError("The NB19 edit probe produced invalid predictions.")
    tags = {"mode": config["mode"], "readout_bins": config["center_bins"], "checkpoint_update": update}
    summary = summarize_responses(panel).assign(**tags)
    path = args.output / "edit_predictions.tsv"
    write_tsv(panel.assign(**tags), path)
    write_tsv(summary, args.output / "paired_region_summary.tsv")
    provenance = {
        **tags, "checkpoint_sha256": checkpoint_digest, "panel_sha256": panel_digest,
        "predictions_sha256": sha256(path),
        "backgrounds": len(original), "forward_records": len(panel),
        "max_baseline_difference": float((check["reproduced"] - check["prediction"]).abs().max()),
    }
    with staged_output(args.output / "probe.json", allow_identical=True) as path:
        path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
