"""Run the v3 common cis-SNP Ridge baseline on the Full400 split."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data_preparation._tables import SEQUENCE_LENGTH, sha256, validate_haplotype_header, write_tsv
from data_preparation.build_haplotypes import BASE_TO_CODE, check_vcf_unchanged, query_snvs, vcf_stamp

from .prepare_manifest import read_full400_manifest


RIDGE_ALPHAS = np.logspace(-2, 4, 13)


def ridge_path(x, y, x_score, alphas):
    frequency = x.mean(axis=0) / 2
    maf = np.minimum(frequency, 1 - frequency)
    keep = np.flatnonzero((np.ptp(x, axis=0) > 0) & (maf >= 0.05))
    if not len(keep) or np.ptp(y) == 0:
        return [np.full(len(x_score), y.mean()) for _ in alphas]

    scaler = StandardScaler().fit(x[:, keep])
    x_fit = np.asfortranarray(scaler.transform(x[:, keep]))
    x_score = scaler.transform(x_score[:, keep])
    return [
        Ridge(alpha=float(alpha), solver="cholesky").fit(x_fit, y).predict(x_score)
        for alpha in alphas
    ]


def fit_ridge(x, y, x_val):
    """Select alpha by mean inner-fold MSE and refit on all training donors."""
    scores = []
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    with threadpool_limits(limits=1):
        for training, held_out in cv.split(x):
            predictions = ridge_path(x[training], y[training], x[held_out], RIDGE_ALPHAS)
            scores.extend(
                (alpha, float(np.mean((prediction - y[held_out]) ** 2)))
                for alpha, prediction in zip(RIDGE_ALPHAS, predictions)
            )

        curve = pd.DataFrame(scores, columns=["alpha", "mse"]).groupby("alpha")["mse"].mean()
        choice = curve.reset_index().sort_values(["mse", "alpha"], ascending=[True, False]).iloc[0]
        alpha = float(choice["alpha"])
        prediction, = ridge_path(x, y, x_val, [alpha])
    return prediction, alpha, float(choice["mse"])


def chromosome_vcf(directory, chrom):
    standard = directory / f"chr{chrom}.vcf.gz"
    if standard.is_file():
        return standard
    candidates = sorted(path for path in directory.glob(f"*chr{chrom}.*.vcf.gz") if path.is_file())
    if len(candidates) != 1:
        raise ValueError(f"Expected one indexed VCF for chr{chrom} in {directory}.")
    return candidates[0]


def extract_dosage(window, donors, vcf):
    variants = list(query_snvs(window, donors, vcf))
    offsets = np.array([offset for offset, _, _, _ in variants], dtype=np.int64)
    refs = np.array([BASE_TO_CODE[ref] for _, ref, _, _ in variants], dtype=np.uint8)
    alts = np.array([BASE_TO_CODE[alt] for _, _, alt, _ in variants], dtype=np.uint8)
    dosage = np.empty((len(donors), len(variants)), dtype=np.uint8)
    for index, (_, _, _, alleles) in enumerate(variants):
        dosage[:, index] = alleles.sum(axis=1)
    return offsets, refs, alts, dosage


def verify_haplotype_sources(records, windows, haplotype_dir, vcfs, windows_digest):
    files = records[["gene_id", "sequence_file"]].drop_duplicates().merge(
        windows[["gene_id", "chrom"]], on="gene_id", validate="many_to_one",
    )
    legacy_files = set()
    for chrom, group in files.groupby("chrom", sort=False):
        vcf_digest = None
        for filename in group["sequence_file"].unique():
            path = haplotype_dir / filename
            with h5py.File(path, "r") as handle:
                validate_haplotype_header(handle, path, windows_digest)
                source_digest = handle.attrs.get("vcf_sha256")
            if source_digest is None:
                legacy_files.add(filename)
                continue
            if vcf_digest is None:
                vcf_digest = sha256(vcfs[chrom])
            if source_digest != vcf_digest:
                raise ValueError(
                    f"VCF SHA-256 mismatch for {path}. "
                    f"Use the VCF that built this HDF5 ({vcfs[chrom]})."
                )
    return legacy_files


def fit_gene(window, records, donors, vcf, haplotype_dir, verify_all):
    offsets, refs, alts, dosage = extract_dosage(window, donors.tolist(), vcf)
    # Use the original v3 spot checks when the HDF5 records the verified VCF digest.
    checked = records if verify_all else records.groupby("split", sort=True).head(1)
    background = None
    for filename, rows in checked.groupby("sequence_file", sort=False):
        path = haplotype_dir / filename
        with h5py.File(path, "r") as handle:
            gene_ids = handle["gene_ids"].asstr()
            donor_ids = handle["donor_ids"].asstr()
            sequences = handle["seqs"]
            for record in rows.itertuples(index=False):
                index = record.sequence_row
                if gene_ids[index] != record.gene_id or donor_ids[index] != record.donor_id:
                    raise ValueError(f"Manifest and HDF5 identities differ in {path}.")
                sequence = sequences[index]
                alleles = sequence[:, offsets]
                if not np.all((alleles == refs) | (alleles == alts)) or not np.array_equal(
                    (alleles == alts).sum(axis=0), dosage[donors.get_loc(record.donor_id)],
                ):
                    raise ValueError(f"VCF dosage mismatch for {record.gene_id}, {record.donor_id} in {path}.")
                if verify_all:
                    # After masking queried sites, all used haplotypes must agree.
                    sequence[:, offsets] = BASE_TO_CODE["N"]
                    if background is None:
                        background = sequence[0]
                    if not np.all(sequence == background):
                        raise ValueError(f"{record.gene_id} has variable HDF5 positions missing from the VCF.")

    training = records.loc[records["split"].eq("train")].sort_values("donor_id")
    validation = records.loc[records["split"].eq("val")].sort_values("donor_id")
    x = dosage[donors.get_indexer(training["donor_id"])].astype(float)
    x_val = dosage[donors.get_indexer(validation["donor_id"])].astype(float)
    prediction, alpha, cv_mse = fit_ridge(x, training["Z"].to_numpy(dtype=float), x_val)
    return validation[["group", "gene_id", "donor_id"]].assign(
        model="ridge_maf05",
        z=validation["Z"].to_numpy(dtype=float),
        prediction=prediction,
        cv_alpha=alpha,
        cv_mse=cv_mse,
    )[["model", "group", "gene_id", "donor_id", "z", "prediction", "cv_alpha", "cv_mse"]]


def run_ridge(records, windows_path, haplotype_dir, vcf_dir):
    windows = pd.read_csv(windows_path, sep="\t", dtype={"gene_id": str, "chrom": str})
    windows = windows.loc[windows["gene_id"].isin(records["gene_id"])]
    if not windows["gene_id"].is_unique or len(windows) != records["gene_id"].nunique():
        raise ValueError("Expected exactly one window per Full400 gene.")
    span = windows["window_end_0based_exclusive"] - windows["window_start_0based"]
    if not span.eq(SEQUENCE_LENGTH).all() or windows["window_start_0based"].lt(0).any():
        raise ValueError("Expected the original 131,072-bp NB08 windows.")

    vcfs = {chrom: chromosome_vcf(vcf_dir, chrom) for chrom in windows["chrom"].unique()}
    vcf_inputs = {path: vcf_stamp(path) for path in vcfs.values()}
    legacy_files = verify_haplotype_sources(records, windows, haplotype_dir, vcfs, sha256(windows_path))
    donors = pd.Index(sorted(records["donor_id"].unique()))
    grouped = records.groupby("gene_id", sort=False)
    results = []
    windows = windows.sort_values(["gene_group", "chrom", "gene_id"])
    for index, window in enumerate(windows.itertuples(index=False), start=1):
        gene_records = grouped.get_group(window.gene_id)
        if not gene_records["group"].eq(window.gene_group).all():
            raise ValueError(f"Group mismatch for {window.gene_id}.")
        results.append(fit_gene(
            window, gene_records, donors, vcfs[window.chrom], haplotype_dir,
            verify_all=gene_records["sequence_file"].isin(legacy_files).any(),
        ))
        if index % 25 == 0:
            print(f"Fitted {index}/{len(windows)} genes", flush=True)
    for path, stamp in vcf_inputs.items():
        check_vcf_unchanged(path, stamp)
    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--haplotypes-dir", type=Path, required=True)
    parser.add_argument("--vcf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    input_paths = {"manifest_sha256": args.manifest, "windows_sha256": args.windows}
    inputs = {name: sha256(path) for name, path in input_paths.items()}
    predictions = run_ridge(
        read_full400_manifest(args.manifest), args.windows, args.haplotypes_dir, args.vcf_dir,
    )
    if any(sha256(path) != inputs[name] for name, path in input_paths.items()):
        raise ValueError("The Full400 manifest or window file changed during the Ridge run.")
    write_tsv(predictions.assign(**inputs), args.output)
    print(f"Wrote {len(predictions):,} validation predictions to {args.output}")


if __name__ == "__main__":
    main()
