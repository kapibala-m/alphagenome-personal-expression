"""Build one chromosome's labeled diploid windows from indexed GRCh37 inputs."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pandas as pd

from ._tables import (
    LABEL_DTYPES, LEGACY_LENGTH, PAIR_COLUMNS, SEQUENCE_LENGTH,
    file_stamp, read_labels, sha256, staged_output,
)


BASES = "ACGTN"
BASE_TO_CODE = {base: code for code, base in enumerate(BASES)}
ENCODING = np.full(256, 255, dtype=np.uint8)
ENCODING[np.frombuffer(BASES.encode("ascii"), dtype=np.uint8)] = np.arange(len(BASES))

# Unphased homozygotes are unambiguous.
GT_TO_ALLELES = {
    "0|0": (0, 0), "0|1": (0, 1), "1|0": (1, 0), "1|1": (1, 1),
    "0/0": (0, 0), "1/1": (1, 1),
}


def run_command(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{command[0]} failed:\n{result.stderr}")
    return result.stdout


def vcf_stamp(vcf):
    files = [file_stamp(vcf.stat())]
    for suffix in (".csi", ".tbi"):
        try:
            files.append(file_stamp(Path(str(vcf) + suffix).stat()))
        except FileNotFoundError:
            files.append(None)
    return tuple(files)


def check_vcf_unchanged(vcf, original):
    if vcf_stamp(vcf) != original:
        raise ValueError(f"VCF or index changed during the run: {vcf}.")


def query_snvs(row, donors, vcf_path):
    """Yield window offsets, alleles and phased calls in the requested donor order."""
    start, end = row.window_start_0based, row.window_end_0based_exclusive
    region = f"{row.chrom}:{start + 1}-{end}"
    query = run_command([
        "bcftools", "query", "-r", region, "-s", ",".join(donors),
        "-f", "%CHROM\t%POS\t%REF\t%ALT[\t%SAMPLE=%GT]\n", str(vcf_path),
    ])

    positions = set()
    for line in query.splitlines():
        chrom, pos, ref, alt, *samples = line.split("\t")
        position = int(pos)
        if chrom != row.chrom:
            raise ValueError(f"{row.gene_id}: unexpected VCF chromosome {chrom}.")
        if not start < position <= end:
            continue
        if not (len(ref) == len(alt) == 1 and ref in "ACGT" and alt in "ACGT" and ref != alt):
            continue

        if position in positions:
            raise ValueError(f"{row.gene_id}: duplicate SNV at {chrom}:{position}.")
        positions.add(position)

        sample_calls = [sample.split("=", 1) for sample in samples]
        if [sample[0] for sample in sample_calls] != donors:
            raise ValueError(f"{row.gene_id}: VCF donors differ from the requested identities or order.")
        alleles = []
        for donor, genotype in sample_calls:
            if genotype not in GT_TO_ALLELES:
                raise ValueError(f"{row.gene_id}, {donor}, {chrom}:{position}: unsupported GT {genotype!r}.")
            alleles.append(GT_TO_ALLELES[genotype])
        yield position - 1 - start, ref, alt, np.asarray(alleles, dtype=np.uint8)


def build_gene(row, donors, fasta_path, vcf_path):
    start, end = row.window_start_0based, row.window_end_0based_exclusive
    region = f"{row.chrom}:{start + 1}-{end}"
    fasta_text = run_command(["samtools", "faidx", str(fasta_path), region])
    reference = "".join(fasta_text.splitlines()[1:]).upper()
    if len(reference) != SEQUENCE_LENGTH:
        raise ValueError(f"{row.gene_id}: unexpected reference length for {region}.")
    reference_codes = ENCODING[np.frombuffer(reference.encode("ascii"), dtype=np.uint8)]
    if (reference_codes == 255).any():
        raise ValueError(f"{row.gene_id}: unsupported reference bases.")

    haplotypes = np.broadcast_to(reference_codes, (len(donors), 2, SEQUENCE_LENGTH)).copy()
    for offset, ref, alt, alleles in query_snvs(row, donors, vcf_path):
        if reference[offset] != ref:
            position = start + offset + 1
            raise ValueError(f"{row.gene_id}: REF mismatch at {row.chrom}:{position}.")
        haplotypes[:, :, offset] = np.where(alleles == 0, BASE_TO_CODE[ref], BASE_TO_CODE[alt])
    return haplotypes


def chromosome_records(windows_path, labels_path, chrom):
    windows = pd.read_csv(
        windows_path, sep="\t",
        dtype={
            "gene_id": str, "chrom": str,
            "window_start_0based": "int64", "window_end_0based_exclusive": "int64",
        },
    )
    windows = windows.loc[windows["chrom"].eq(chrom)]
    if windows.empty or windows["gene_id"].isna().any() or not windows["gene_id"].is_unique:
        raise ValueError(f"Expected unique gene windows for chr{chrom}.")
    span = windows["window_end_0based_exclusive"] - windows["window_start_0based"]
    if (windows["window_start_0based"] < 0).any() or not span.eq(SEQUENCE_LENGTH).all():
        raise ValueError(f"Expected nonnegative, {SEQUENCE_LENGTH}-bp windows for chr{chrom}.")

    labels = read_labels(labels_path)
    donors = sorted(labels["donor_id"].unique())
    pairs = pd.MultiIndex.from_product([windows["gene_id"], donors], names=PAIR_COLUMNS)
    records = labels.set_index(PAIR_COLUMNS)[list(LABEL_DTYPES)].reindex(pairs)
    if records.isna().any().any():
        raise ValueError(f"Incomplete gene–donor label coverage for chr{chrom}.")
    return windows, donors, records


def legacy_rows(h5):
    if not bool(h5.attrs.get("complete", False)):
        raise ValueError("The legacy chromosome sequence file must be complete.")
    genes = h5["gene_ids"].asstr()[:].reshape(-1)
    donors = h5["donor_ids"].asstr()[:].reshape(-1)
    if h5["seqs"].shape != (len(genes), 2, LEGACY_LENGTH) or len(genes) != len(donors):
        raise ValueError("Expected diploid sequences and matching IDs in the legacy file.")
    return pd.DataFrame({"gene_id": genes, "donor_id": donors, "row": np.arange(len(genes))}).set_index(
        PAIR_COLUMNS, verify_integrity=True,
    )["row"]


def write_chromosome(args):
    windows, donors, records = chromosome_records(args.windows, args.labels, args.chrom)
    if not args.fasta.is_file() or not args.vcf.is_file():
        raise FileNotFoundError("Both the reference FASTA and chromosome VCF are required.")

    output = args.out_dir / f"chr{args.chrom}.h5"
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    donor_rank = pd.Index(donors)
    length = len(records)
    vcf_input = vcf_stamp(args.vcf)
    legacy_context = nullcontext() if args.legacy_h5 is None else h5py.File(args.legacy_h5, "r")
    with legacy_context as old, staged_output(output) as partial, h5py.File(partial, "w") as h5:
        old_rows = None if old is None else legacy_rows(old)
        h5.attrs.update({
            "complete": False,
            "labels_complete": False,
            "sequence_length": SEQUENCE_LENGTH,
            "base_encoding": "A=0,C=1,G=2,T=3,N=4",
            "orientation": "genomic_forward",
            "variants_applied": "SNVs_only",
            "window_sha256": sha256(args.windows),
            "vcf_sha256": sha256(args.vcf),
            "source_manifest_sha256": sha256(args.labels),
            "builder_sha256": sha256(Path(__file__)),
        })
        string_dtype = h5py.string_dtype("utf-8")
        for name in PAIR_COLUMNS:
            h5.create_dataset(
                "gene_ids" if name == "gene_id" else "donor_ids",
                data=records.index.get_level_values(name).to_numpy(dtype=object),
                dtype=string_dtype,
            )
        seqs = h5.create_dataset(
            "seqs", shape=(length, 2, SEQUENCE_LENGTH), dtype=np.uint8,
            chunks=(1, 2, SEQUENCE_LENGTH), compression="gzip", compression_opts=4,
            shuffle=True, fletcher32=True,
        )
        for name, dtype in LABEL_DTYPES.items():
            h5.create_dataset(
                name, data=records[name].to_numpy(dtype=dtype), compression="gzip",
                compression_opts=4, fletcher32=True,
            )

        for index, row in enumerate(windows.itertuples(index=False)):
            haplotypes = build_gene(row, donors, args.fasta, args.vcf)
            if old_rows is not None:
                gene_rows = old_rows.loc[row.gene_id]
                positions = donor_rank.get_indexer(gene_rows.index)
                if len(positions) != len(donors) or (positions < 0).any():
                    raise ValueError(f"{row.gene_id}: legacy donor identities differ.")
                flank = (SEQUENCE_LENGTH - LEGACY_LENGTH) // 2
                np.testing.assert_array_equal(
                    haplotypes[positions, :, flank:flank + LEGACY_LENGTH],
                    old["seqs"][gene_rows.to_numpy()],
                )
            start = index * len(donors)
            seqs[start:start + len(donors)] = haplotypes
            if (index + 1) % 10 == 0:
                print(f"chr{args.chrom}: {index + 1}/{len(windows)} genes", flush=True)

        check_vcf_unchanged(args.vcf, vcf_input)
        h5.attrs["central_49kb_verified"] = old is not None
        h5.attrs["labels_complete"] = True
        h5.attrs["complete"] = True

    print(f"Wrote {length:,} gene–donor records to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrom", required=True, choices=[str(chrom) for chrom in range(1, 23)])
    parser.add_argument("--windows", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--fasta", required=True, type=Path)
    parser.add_argument("--vcf", required=True, type=Path)
    parser.add_argument("--legacy-h5", type=Path, help="Check each central 49,152-bp segment against NB04.")
    parser.add_argument("--out-dir", required=True, type=Path)
    write_chromosome(parser.parse_args())


if __name__ == "__main__":
    main()
