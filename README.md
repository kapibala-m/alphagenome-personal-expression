# Fine-Tuning and Evaluation of AlphaGenome for Personalized Gene Expression Prediction

We built a diploid expression predictor on top of AlphaGenome using phased haplotypes from 421 GEUVADIS donors. The expression head scores each haplotype, and the model averages the two scores. The training loss combines single-donor expression z-scores and within-gene expression differences between donors. We compared head-only tuning and LoRA fine-tuning with cis-SNP Ridge and used a synthetic motif-count task to test transfer to held-out loci.

## Recorded results

| Evaluation | Mean within-gene Pearson r | Archived evidence |
| --- | --- | --- |
| Full400 Random validation, 200 genes and 17 donors per gene | Head-only **0.180279**, LoRA **0.248617**, cis-SNP Ridge **0.337672** | [NB15/NB16 validation summary](results/full400_saved_validation.tsv) |
| Unseen expression, 670 genes on seven held-out chromosomes | Head-only **0.048090**, LoRA **0.043512** across all 421 donors | [NB15 unseen expression summary](results/nb15_saved_unseen670.tsv) |
| Synthetic motif-count prediction with 256-bin LoRA | **0.731616** at 32 seen loci and **−0.006068** at 16 unseen loci, using the same 64 held-out donors | [NB19 transfer summary](results/nb19_saved_transfer.tsv) |

The [results index](results/README.md) traces each table to the original notebook output. It also covers the correct-donor matching control, frozen fusion, and paired motif edit scoring.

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

## Full workflow

1. [Data preparation](data_preparation/README.md) describes the NB02 corrected expression input, the benchmark splits, and the 131,072 bp diploid HDF5 windows.
2. [Expression benchmark](expression/README.md) covers Head-only and LoRA training, cis-SNP Ridge, unseen-gene evaluation, and the NB16 matching control.
3. [Motif transfer](motif_transfer/README.md) covers the NB19 donor split, synthetic targets, 10-bin and 256-bin readouts, and fixed-checkpoint probe.

The tables come from the original full-scale runs. Full reruns use the external GEUVADIS inputs, the project's NB02 export, and the pretrained AlphaGenome-PyTorch weights listed in the guides. Head and LoRA training use the Python 3.12+ environment described in the [expression guide](expression/README.md#training-and-inference).
