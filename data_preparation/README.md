# Data preparation

These commands reconstruct the GEUVADIS input tables and diploid HDF5 files used for the expression benchmark. They follow the donor assignments, label definitions, and window coordinates in the original notebooks.

## Inputs

- Benchmark `gene_class.csv`, `corrected_log_tpm.annot.csv.gz`, and `samples.csv` from the protocol used in NB03. The cohort table uses `sample` and `population` columns. `train.h5` and `val.h5` provide `genes` and `samples`. The commands also accept their `.h5.gz` versions. [Benchmark code at the recorded revision](https://github.com/ni-lab/finetuning-enformer/tree/437ecf0f8a154a95637ac89207dc24182c73dc16) · [Benchmark HDF5 data](https://huggingface.co/anikethjr/finetuning-enformer/tree/main/data)
- `gencode.v12.annotation.gtf.gz`, the Ensembl GRCh37 primary-assembly FASTA with a `.fai` index, and indexed phased GEUVADIS chromosome VCFs. Use the same reference and VCF build as in NB04. The scripts expect contig names `1` through `22` in the FASTA and VCFs. [GENCODE release 12](https://www.gencodegenes.org/human/release_12.html)
- The project's [corrected expression matrix](#nb02-corrected-expression), with `TargetID` and one column per donor. The archived NB02 export supports an exact historical rerun. Regenerating it requires the original assay map from NB01.

If you have the archived gene manifest and donor split tables (`gene_manifest.tsv` and `gene_donor_splits.tsv` from NB03), use them in steps 2 and 3. The original dataset manifest (`dataset_manifest.tsv.gz` from NB05) can supply the expression labels for steps 4 and 5.

## NB02 corrected expression

For a numerical rerun of the historical experiments, obtain the project's NB02 `corrected_log_tpm.csv.gz` from its research archive and place it in `data/raw/`. The Enformer benchmark's `corrected_log_tpm.annot.csv.gz` supplies gene annotations for step 1. NB02 used the benchmark authors' companion corrected expression file as a reference check. [Enformer benchmark methods and data](https://pmc.ncbi.nlm.nih.gov/articles/PMC13386774/)

To regenerate the project export, use the uncorrected `GD660.GeneQuantRPKM.txt.gz` and the original assay map (`rna_donor_sample.tsv`, NB01). The map pairs the SDRF `Characteristics[individual]` with `Assay Name` and assigns one assay to each of 462 selected donors. [GEUVADIS study E-GEUV-1](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-GEUV-1)

1. Sort the map by assay name, select those 462 expression columns, and rename them to donor IDs.
2. Divide RPKM by each assay's sum across genes and multiply by one million to obtain TPM. Keep genes with zero TPM in fewer than half of the assays.
3. Compute `ln(TPM + 0.01)`, standardize each gene across all 462 assays, and fit 10 components on the assay-by-gene matrix using `PCA(n_components=10, svd_solver="full")`.
4. Subtract the product of PCA scores and component loadings, invert the gene-wise standardization, and export the corrected values as `corrected_log_tpm.csv.gz` with the original `TargetID` values. Step 2 of the workflow below selects the 421 benchmark donors when constructing labels.

These steps follow the project notebook `02_rnaseq_preprocessing.ipynb` and use the assay selections recorded in NB01. Keep the map and corrected matrix together when restoring the research archive.

## Run the workflow

Run from the repository root with Python 3.11 or later, `samtools`, and `bcftools` on `PATH`. The examples use Bash and keep inputs and generated files under `data/`.

```bash
python -m pip install -r data_preparation/requirements.txt
mkdir -p data/scratch
```

1. Recover the gene–donor assignments from the original train and validation files. Each seen gene must have 327 training and 17 validation donors before any remaining pairs become test records. For compressed HDF5 inputs, use a scratch filesystem with room to unpack the largest file.

   ```bash
   python -m data_preparation.prepare_splits \
     --gene-class data/raw/gene_class.csv \
     --annotation data/raw/corrected_log_tpm.annot.csv.gz \
     --gtf data/raw/gencode.v12.annotation.gtf.gz \
     --cohort data/raw/samples.csv \
     --train data/raw/train.h5.gz --validation data/raw/val.h5.gz \
     --scratch-dir data/scratch --out-dir data/derived
   ```

2. Generate the expression labels against these assignments.

   ```bash
   python -m data_preparation.prepare_labels \
     --splits data/derived/gene_donor_splits.tsv \
     --expression data/raw/corrected_log_tpm.csv.gz \
     --output data/derived/labels.tsv.gz
   ```

3. Build the windows around the strand-specific GENCODE TSS.

   ```bash
   python -m data_preparation.prepare_windows \
     --gene-manifest data/derived/gene_manifest.tsv \
     --fasta-index data/raw/GRCh37.fa.fai \
     --output data/derived/gene_windows.tsv
   ```

4. Build one HDF5 file per chromosome. The loop skips existing final files and returns a nonzero status if a build fails. Each attempt stages its files separately, so rerunning the loop can continue after a killed job. Use a fresh output directory when preparing a different set of inputs. Keep the VCF and its index fixed throughout the build. To verify the central sequence against an existing NB04 file, pass `--legacy-h5` with that chromosome's 49,152 bp HDF5 file.

   ```bash
   (
     for chrom in {1..22}; do
       if [[ -f "data/derived/haplotypes/chr${chrom}.h5" ]]; then
         continue
       fi
       python -m data_preparation.build_haplotypes \
         --chrom "$chrom" --windows data/derived/gene_windows.tsv \
         --labels data/derived/labels.tsv.gz --fasta data/raw/GRCh37.fa \
         --vcf "data/raw/chr$chrom.vcf.gz" --out-dir data/derived/haplotypes || exit "$?"
     done
   )
   ```

5. Assemble the final manifest by matching the stored gene and donor IDs to HDF5 rows. Pass the same window table used to build those HDF5 files.

   ```bash
   python -m data_preparation.assemble_manifest \
     --windows data/derived/gene_windows.tsv --labels data/derived/labels.tsv.gz \
     --haplotypes-dir data/derived/haplotypes \
     --output data/derived/dataset_manifest.tsv.gz
   ```

## Optional HDF5 fingerprint preflight

On POSIX systems, parallel Full400 or unseen evaluation jobs can share a fingerprint file for completed HDF5 inputs. Run the preflight on the filesystem the jobs will read and pass the output as `--haplotype-fingerprints`.

```bash
python -m data_preparation.haplotypes \
  --haplotypes-dir data/derived/haplotypes \
  --windows data/derived/gene_windows.tsv \
  --output data/derived/haplotype_fingerprints.json
```

Each reader checks the open file's identity and timestamps before reusing its SHA-256. Windows readers calculate the SHA-256 from the HDF5 contents at startup. Generate new fingerprints for each new input version.

## Five-population donor labels

The NB16 matching control and NB19 donor split use the original CEU, FIN, GBR, TSI, and YRI labels. Generate their shared input from the same benchmark `samples.csv` and the GEUVADIS `E-GEUV-1.sdrf.txt` metadata used in NB01. The script checks agreement across the SDRF donor fields and ancestry fields, including the original `Finland` normalization. It also checks donor coverage, the five population counts, and agreement with the original YRI/Non-YRI cohort.

```bash
python -m data_preparation.prepare_population \
  --cohort data/raw/samples.csv \
  --metadata data/raw/E-GEUV-1.sdrf.txt \
  --output data/derived/donor_population.tsv
```

## Benchmark conventions

| Gene group | Genes | Train donors per gene | Validation donors per gene | Test donors per gene |
| --- | ---: | ---: | ---: | ---: |
| Random | 200 | 327 | 17 | 77 |
| Population (`yri_split`) | 200 | 327 Non-YRI | 17 Non-YRI | 77 YRI |
| Held-out chromosomes | 670 | 0 | 0 | 421 |

The expected full manifest has 450,470 gene–donor rows. The split is defined for each gene, so a donor can be in different splits at different genes.

NB01 identifies the benchmark donors in the expression and genotype inputs. The benchmark uses the 421 selected donors from the [NB02 export](#nb02-corrected-expression).

`Y` is the corrected log-TPM cast to float32. `Z` is the within-gene z-score computed from `Y` across all 421 donors with `ddof=0`. `P` uses average ranks for ties and is stored as a float64 percentile. The full-cohort preprocessing and label definitions match the historical benchmark.

`seqs` has shape `(records, 2, 131072)`. Both haplotypes are stored in genomic-forward orientation as uint8 codes `A=0, C=1, G=2, T=3, N=4`. Reconstruction applies biallelic A/C/G/T SNVs, retains phase, and checks each VCF reference allele against the FASTA. Each record has a zero-based `sequence_row` within its `sequence_file` and shares that row with `gene_ids`, `donor_ids`, `Y`, `Z`, and `P`.

New chromosome files record the source VCF's SHA-256 in the `vcf_sha256` attribute for the Ridge input check.

| Entry point | Original source |
| --- | --- |
| `prepare_population.py` | NB01 donor metadata and five-population cohort audit |
| `prepare_splits.py` | NB03 gene selection and per-gene donor splits |
| `prepare_labels.py` | NB05 expression label construction |
| `prepare_windows.py` | NB04 strand-aware window anchor and NB08 extension |
| `build_haplotypes.py` | NB04 per-gene haplotypes and NB08 chromosome builder |
| `assemble_manifest.py` | NB08 sequence-row and label alignment |

## Verify the data preparation checks

Run the regression tests with synthetic inputs from the repository root.

```bash
python -m unittest discover -s tests -v
```
