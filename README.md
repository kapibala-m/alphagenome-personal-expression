# Fine-Tuning and Evaluation of AlphaGenome for Personalized Gene Expression Prediction

This project studies how fine-tuning AlphaGenome affects prediction of expression differences between donors for the same gene, and how well those predictions transfer to genes on held-out chromosomes.

## My contribution

I implemented the diploid expression predictor and designed its training loss under Sai Zhang's supervision. The model uses phased haplotypes from 421 GEUVADIS donors. It scores each haplotype with a learned expression head and averages the two scores. The loss includes errors on individual expression z-scores and on expression differences between donors at the same gene. I ran the matched expression comparisons and designed the synthetic motif-count experiment to test transfer to new loci. [Diploid predictor](src/nb11_pairwise_model.py#L19-L38) · [Training loss](expression/train.py#L409-L413)

## Recorded results

| Evaluation | Mean within-gene Pearson r | Archived evidence |
| --- | --- | --- |
| Full400 Random validation, 200 genes and 17 donors per gene | Head-only **0.180279**, LoRA **0.248617**, cis-SNP Ridge **0.337672** | [NB15/NB16 validation summary](results/full400_saved_validation.tsv) |
| Unseen expression, 670 genes on seven held-out chromosomes | Head-only **0.048090**, LoRA **0.043512** across all 421 donors | [NB15 unseen expression summary](results/nb15_saved_unseen670.tsv) |
| Synthetic motif-count prediction with 256-bin LoRA | **0.731616** at 32 seen loci and **−0.006068** at 16 unseen loci, using the same 64 held-out donors | [NB19 transfer summary](results/nb19_saved_transfer.tsv) |

LoRA improved on head-only tuning with the same loss, and cis-SNP Ridge had the highest mean correlation on the matched validation set. The held-out expression evaluation changes both the gene set and the number of donors scored per gene. The expression labels follow the original full-cohort preprocessing. [Expression benchmark](expression/README.md) · [Label definitions](data_preparation/README.md#benchmark-conventions)

The motif experiment keeps the counting rule and test donors fixed across seen and unseen loci. A linear control supplied with the true motif-count difference recovered the synthetic target at new loci. The sequence model scored near zero at those loci even with pooling over the full counting window. [Motif transfer experiment](motif_transfer/README.md#transfer-results)

## Full workflow

The tables report the original full-scale runs. Rerunning them requires external GEUVADIS inputs and the project's archived corrected expression matrix. The neural runs use pinned pretrained weights and a Python 3.12+ environment. The [results index](results/README.md) lists the notebook sources and available rerun commands.

1. [Data preparation](data_preparation/README.md) covers the corrected expression matrix, benchmark splits, and 131,072 bp diploid windows.
2. [Expression benchmark](expression/README.md) covers Head-only and LoRA training, cis-SNP Ridge, unseen-gene evaluation, and the correct-donor matching control.
3. [Motif transfer workflow](motif_transfer/README.md#run-locally) covers the donor split, synthetic targets, two readout spans, and fixed-checkpoint edit probe.

## CPU smoke example

Use Python 3.11 and run from the repository root. The example exercises label creation, Ridge, the matching statistic, and the known-feature control on synthetic inputs using the CPU dependencies below.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m examples.cpu_smoke
```

On Windows PowerShell, run with Python 3.11 on `PATH` and use the virtual environment's Python directly.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m examples.cpu_smoke
```
