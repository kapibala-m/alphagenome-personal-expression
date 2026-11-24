"""Recover the benchmark gene manifest and its per-gene donor assignments."""

import argparse
import gzip
from pathlib import Path
import re
import shutil
import tempfile

import h5py
import pandas as pd

from ._tables import PAIR_COLUMNS, write_tsv


SEEN_GROUPS = ["random_split", "yri_split"]


def read_gene_coordinates(path, gene_ids):
    open_gtf = gzip.open if path.suffix == ".gz" else open
    records = []

    with open_gtf(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"Invalid GTF record in {path}")
            if fields[2] != "gene":
                continue

            match = re.search(r'gene_id "([^"]+)"', fields[8])
            if match is None:
                raise ValueError(f"Missing gene_id in {path}")
            gene_id = match.group(1)
            if gene_id not in gene_ids:
                continue

            start, end, strand = int(fields[3]) - 1, int(fields[4]), fields[6]
            if strand not in {"+", "-"} or not 0 <= start < end:
                raise ValueError(f"Invalid coordinates or strand for {gene_id}")
            records.append({
                "gene_id": gene_id,
                "gtf_chrom": fields[0].removeprefix("chr"),
                "start_0based": start,
                "end_0based_exclusive": end,
                "strand": strand,
                "tss_0based": start if strand == "+" else end - 1,
            })

    if {record["gene_id"] for record in records} != gene_ids:
        raise ValueError("The GTF must contain every selected versioned gene ID.")
    return pd.DataFrame(records)


def prepare_genes(gene_class_path, annotation_path, gtf_path):
    classes = pd.read_csv(gene_class_path, usecols=["gene", "class"], dtype=str)
    classes = classes.rename(columns={"gene": "author_gene_name", "class": "gene_group"})
    if classes.isna().any().any() or classes["author_gene_name"].duplicated().any():
        raise ValueError("Missing or duplicated initial gene assignments.")
    if set(classes["gene_group"]) != {*SEEN_GROUPS, "unseen"}:
        raise ValueError("Expected random_split, yri_split, and unseen gene groups.")

    columns = {
        "TargetID": str,
        "our_gene_name": str,
        "Chr": str,
        "EUR_eGene": "boolean",
        "YRI_eGene": "boolean",
    }
    annotation = pd.read_csv(annotation_path, usecols=columns, dtype=columns).rename(columns={
        "TargetID": "gene_id", "our_gene_name": "author_gene_name", "Chr": "chrom",
    })
    eligible = annotation.loc[annotation["EUR_eGene"].fillna(False)]
    initial = classes.merge(eligible, on="author_gene_name", how="left", validate="one_to_one")
    if initial.isna().any().any():
        raise ValueError("An initial gene assignment has no complete eGene annotation.")
    if initial[["gene_group", "chrom"]].drop_duplicates()["chrom"].duplicated().any():
        raise ValueError("Initial gene groups must occupy disjoint chromosomes.")

    seen = initial.loc[initial["gene_group"].isin(SEEN_GROUPS)]
    unseen = eligible.loc[~eligible["chrom"].isin(seen["chrom"])].assign(gene_group="unseen")
    groups = pd.concat([seen, unseen], ignore_index=True)
    if groups.isna().any().any() or not groups["gene_id"].is_unique:
        raise ValueError("Missing or duplicated selected gene annotations.")
    if not groups["author_gene_name"].is_unique:
        raise ValueError("Selected author gene names must be unique.")
    if groups["gene_group"].value_counts().to_dict() != {
        "random_split": 200, "yri_split": 200, "unseen": 670,
    }:
        raise ValueError("Expected 200 random, 200 population, and 670 unseen genes.")

    coordinates = read_gene_coordinates(gtf_path, set(groups["gene_id"]))
    genes = groups.merge(coordinates, on="gene_id", validate="one_to_one")
    if not genes["chrom"].eq(genes["gtf_chrom"]).all():
        raise ValueError("Benchmark and GTF chromosome annotations disagree.")

    return genes[[
        "gene_id", "author_gene_name", "gene_group", "chrom", "start_0based",
        "end_0based_exclusive", "strand", "tss_0based", "EUR_eGene", "YRI_eGene",
    ]]


def read_assignments(path, split, scratch_dir):
    def from_h5(h5_path):
        with h5py.File(h5_path, "r") as handle:
            return pd.DataFrame({
                "author_gene_name": handle["genes"].asstr()[:].reshape(-1),
                "donor_id": handle["samples"].asstr()[:].reshape(-1),
                "split": split,
            })

    if path.suffix != ".gz":
        return from_h5(path)

    with tempfile.TemporaryDirectory(prefix="benchmark-", dir=scratch_dir) as scratch:
        unpacked = Path(scratch) / "assignments.h5"
        with gzip.open(path, "rb") as source, unpacked.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=8 * 1024**2)
        return from_h5(unpacked)


def recover_splits(genes, cohort, train, validation):
    if (
        cohort.isna().any().any()
        or not cohort["donor_id"].is_unique
        or cohort["population"].value_counts().to_dict() != {"Non-YRI": 344, "YRI": 77}
    ):
        raise ValueError("Expected 344 Non-YRI and 77 YRI donors with unique IDs.")

    seen_names = set(genes.loc[genes["gene_group"].isin(SEEN_GROUPS), "author_gene_name"])
    for assignments, split, expected in [(train, "train", 327), (validation, "val", 17)]:
        if set(assignments["author_gene_name"]) != seen_names:
            raise ValueError("Train and validation HDF5 must both cover all seen genes.")
        if not set(assignments["donor_id"]).issubset(cohort["donor_id"]):
            raise ValueError("A split contains a donor outside the benchmark cohort.")
        counts = assignments.groupby("author_gene_name").size()
        wrong_counts = counts[counts.ne(expected)]
        if not wrong_counts.empty:
            raise ValueError(
                f"Expected {expected} {split} donors per seen gene. "
                f"{wrong_counts.index[0]} has {wrong_counts.iloc[0]}."
            )

    known = pd.concat([train, validation], ignore_index=True).merge(
        genes[["author_gene_name", "gene_id"]], on="author_gene_name", validate="many_to_one",
    )
    if known.duplicated(PAIR_COLUMNS).any():
        raise ValueError("A gene–donor pair appears more than once across train and validation.")

    pairs = genes[["gene_id", "gene_group"]].rename(columns={"gene_group": "group"}).merge(
        cohort[["donor_id"]], how="cross",
    ).merge(
        known[[*PAIR_COLUMNS, "split"]], on=PAIR_COLUMNS, how="left", validate="one_to_one",
    )
    pairs["split"] = pairs["split"].fillna("test")
    yri_genes = pairs.loc[pairs["group"].eq("yri_split")]
    yri_donors = set(cohort.loc[cohort["population"].eq("YRI"), "donor_id"])
    if not yri_genes["split"].eq("test").eq(yri_genes["donor_id"].isin(yri_donors)).all():
        raise ValueError("Test donors must be exactly the YRI donors for each yri_split gene.")
    return pairs[["gene_id", "group", "donor_id", "split"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-class", required=True, type=Path)
    parser.add_argument("--annotation", required=True, type=Path)
    parser.add_argument("--gtf", required=True, type=Path)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    genes = prepare_genes(args.gene_class, args.annotation, args.gtf)
    cohort = pd.read_csv(
        args.cohort, usecols=["sample", "population"], dtype=str,
    ).rename(columns={"sample": "donor_id"})
    train = read_assignments(args.train, "train", args.scratch_dir)
    validation = read_assignments(args.validation, "val", args.scratch_dir)
    splits = recover_splits(genes, cohort, train, validation)
    write_tsv(genes, args.out_dir / "gene_manifest.tsv")
    write_tsv(splits, args.out_dir / "gene_donor_splits.tsv")
    print(splits.groupby(["group", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
