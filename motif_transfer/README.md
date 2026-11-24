# NB19 motif-count transfer

The pilot asks whether an AlphaGenome readout trained on a known sequence rule can recover it at new loci. Both readouts receive the same 131,072 bp diploid GEUVADIS sequence. The shared synthetic target is the mean count of exact `CACGTG` matches across the two donor haplotypes, minus the corresponding GRCh37 reference count, divided by a training-only scale. Counts use the central 32,768 bp. The scale is the root mean within-gene variance over the 32 seen training loci (`ddof=0`, saved value 0.365970). In the locus-specific control, balanced seeded signs multiply that target separately within the seen and unseen sets.

## Donors, loci, and checkpoint selection

| Split | Loci | Donors per locus | Records |
| --- | ---: | ---: | ---: |
| Train | 32 seen | 96 | 3,072 |
| Validation | 32 seen | 32 | 1,024 |
| Seen test | 32 seen | 64 | 2,048 |
| Unseen test | 16 unseen | 64 | 1,024 |

The global split is stratified by the five GEUVADIS populations using seeds 42, 43, and 44. Both tests share the same 64 donors. There are 229 unused donors. The seen and unseen candidate pools come from the 400 seen and 670 unseen NB08 loci on disjoint chromosomes. Candidate loci in each pool are selected in a seeded, chromosome-interleaved order using 96 training donors' genotypes. A locus qualifies if at least eight of those donors have a nonmodal motif count. Unseen loci enter the target manifest only in `unseen_test`.

Cells 15–19 record a shared pretrained backbone, fresh prediction heads and LoRA adapters, seed 42, a matched training-pair stream, disabled augmentation, and synthetic pairwise MSE. Each arm uses one GPU, 2,000 updates and eight pairs per update. The checkpoint with the lowest seen-validation all-pairs MSE is selected before held-out scoring. All six recorded arms selected update 2,000. The original four arms cross 10-bin pooling (1,280 bp) with Head and LoRA and the two target rules. The two 256-bin arms use the shared rule and pool the full 32,768 bp counting window.

## Saved results and application claims

The tables preserve numbers as displayed in the original notebook.

Pair skill is one minus the all-pairs MSE divided by the MSE of a zero-difference prediction. Mean Pearson \(r\) weights every scored gene equally. Constant targets are excluded and constant predictions on variable targets score zero.

| Claim | Evidence |
| --- | --- |
| The count difference defines a shared rule. | Cell 8 records the diploid count difference and training-only scaling. The target contains no expression measurements. |
| A linear model supplied with the count difference recovers the target at new loci. | Cells 9–10 fit a common linear readout on seen training rows. It gives **mean per-gene \(r=1.0\)** and effectively zero all-pairs MSE on unseen test for the shared rule. For locus-specific signs, its unseen test pair skill is −0.038995. Gene-specific fits recover the signed rule at seen loci using training coefficients for those loci. [Saved controls](../results/nb19_saved_known_feature_controls.tsv) |
| With full counting-window pooling, the sequence model reaches about 0.73 at seen loci and stays near zero at new loci. | Cell 31 reports **0.731616** on the 32 seen loci and **−0.006068** on the 16 unseen loci for **256-bin LoRA**, using the same 64 held-out donors. Unseen test pair skill is −0.067995 relative to a zero-difference predictor. [Saved training and transfer scores](../results/nb19_saved_transfer.tsv) |

The application numbers refer to 256-bin LoRA on the shared target. The conclusion applies to transfer in this pilot. The 0.73 score is the equal-weight mean of within-gene correlations on the seen test split.

### Fixed-checkpoint motif edits

Cells 23–26 choose one test donor per locus using sorted donor ID and form 360 forward records across 48 backgrounds. Each active edit creates or destroys one motif on one haplotype. Its neutral match has the same haplotype, region, reference base and alternate base, with zero count change. The central region is 1,280 bp. The two flanks lie inside the 32,768 bp counting window.

The response ratio is the active-minus-neutral prediction change divided by the signed target change. Summaries include genes with pairs in both regions. Cells 32–34 use the same backgrounds and edits for the two pooling spans. With 256-bin LoRA at unseen loci, the mean matched creation response is **0.286951** centrally and **0.015721** in the flanks across 16 loci. The unseen destruction comparison covers four loci. Cell 27 places most natural test variation in the flanking count component, which attains 0.954328 pair skill on unseen test versus 0.045672 for the central component. [Saved edit responses](../results/nb19_saved_edit_responses.tsv)

## Run locally

Start with the [NB08 inputs and five-population labels](../data_preparation/README.md) and the [pretrained weights and software](../expression/README.md). NB19 needs the full NB08 dataset manifest, windows and chromosome HDF5 files, indexed GRCh37 FASTA, and a tab-separated table with `donor_id` and the original `population` (CEU, FIN, GBR, TSI, or YRI). Generate the table with `data_preparation.prepare_population`. The original notebook took those labels from the NB18 test manifest. `prepare` uses NumPy, pandas, h5py, scikit-learn, and `samtools`. Training uses PyTorch and AlphaGenome-PyTorch. The examples use Bash and write derived data under `data/`.

```bash
targets=data/derived/nb19
windows=data/derived/gene_windows.tsv
haplotypes=data/derived/haplotypes
weights=data/models/model_fold_0.safetensors

python -m motif_transfer.prepare \
  --dataset-manifest data/derived/dataset_manifest.tsv.gz \
  --donor-population data/derived/donor_population.tsv \
  --windows "$windows" --haplotypes-dir "$haplotypes" \
  --fasta data/raw/GRCh37.fa --output "$targets"
```

The target directory contains the donor split, selected loci and effect signs, target manifest, input hashes, and known-feature control summary. Training, checkpoint continuation, and the edit probe verify the recorded HDF5 SHA-256 fingerprints. For target directories created before those fingerprints were recorded, run `prepare` with a fresh output directory. Archived NB08 chromosome files can serve as inputs to preparation.

```bash
world=shared
mode=lora
bins=256
run="data/runs/nb19/${world}/${mode}_bins${bins}"

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m torch.distributed.run --standalone --nproc-per-node=1 --module motif_transfer.train \
  --targets-dir "$targets" --windows "$windows" --haplotypes-dir "$haplotypes" \
  --weights "$weights" --world "$world" --mode "$mode" --center-bins "$bins" --output "$run"
```

Use `--stop-after` to save training progress at a given update. Only scheduled validation updates and the last update in the full training budget participate in best-checkpoint selection. Use `--resume` with the same inputs and trainer source to continue a run. The trainer emits the validation history and, after the full budget, `evaluation_summary.tsv` and aligned predictions for validation and both test splits.

```bash
python -m motif_transfer.probe \
  --targets-dir "$targets" --windows "$windows" --haplotypes-dir "$haplotypes" \
  --weights "$weights" --run "$run" --output "$run/probe"
```

The probe uses one completed shared-target run, verifies its checkpoint and held-out prediction artifacts, and checks that unedited backgrounds reproduce the saved test predictions. It emits edit predictions and a paired region summary. Both pooling spans regenerate the panel from the same seeded rules and record its SHA-256 for comparison.

## Original sources

| Stage | Notebook and recovered scripts |
| --- | --- |
| Input index, split and targets | NB19 Cells 3–8 and `nb19_extract_mechanism_features.py` |
| Known-feature controls | NB19 Cells 9–10 |
| Loading and training | NB19 Cells 12–21 and 29–31, `nb19_synthetic_runtime.py`, `nb19_preflight.py`, `nb19_train_synthetic.py`, and `nb19_train_synthetic_readout256.py` |
| Paired edit generation, inference and summary | NB19 Cells 23–26 and 32–34, `nb19_motif_edit_probe.py` and `nb19_motif_edit_probe_readout256.py` |

Notebook source is `NB19_transfer_mechanism_diagnostics.ipynb.ipynb`. The local package shares the Full400 sampling and checkpoint engine. A full rerun needs the original input files and suitable compute.

## Local regression tests

Run from the repository root with the training dependencies installed.

```bash
python -m unittest discover -s motif_transfer/tests -v
python -m unittest discover -s expression/tests -p test_training.py -v
```
