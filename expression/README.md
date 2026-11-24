# Full400 expression benchmark

For the 200 Random-split genes, Head-only, LoRA, and cis-SNP Ridge were scored on the same 17 validation donors per gene. We computed Pearson r within each gene and averaged the 200 correlations.

| Model | Mean per-gene Pearson r | Historical run and result file | Local entry point |
| --- | ---: | --- | --- |
| Head-only | 0.180279 | `results/nb14/full400_seed42/head/best_val_predictions.tsv` | `python -m expression.train --mode head` |
| LoRA | 0.248617 | `results/nb14/full400_seed42/lora/best_val_predictions.tsv` | `python -m expression.train --mode lora` |
| v3 cis-SNP Ridge | 0.337672 | `results/nb15/linear_baselines_v3/validation_predictions.tsv` (`ridge_maf05`) | `python -m expression.ridge` |

[Saved validation summary](../results/full400_saved_validation.tsv) records the six-decimal means displayed by **NB16 Cell P2-3** for both groups. **NB15 Cells 29–30** matched the models on gene, donor, group and expression label, then calculated the mean per-gene correlation. NB15 used the calibrated Head and LoRA predictions for its joint table. NB16 verified that subtracting a per-gene offset leaves their within-gene correlations unchanged.

## Data and software

Follow the [data preparation guide](../data_preparation/README.md) or use the archived NB03 gene manifest, NB08 dataset manifest, NB08 `gene_windows.tsv` and matching chromosome HDF5 files. The target is the historical `Z` label standardized within each gene across all 421 donors.

For Ridge or data preparation use Python 3.11 or later. Run the installation command below from the repository root. Ridge also uses `bcftools` and the same indexed phased GEUVADIS VCFs as the haplotype builder.

```bash
python -m pip install -r data_preparation/requirements.txt scikit-learn
```

### Training and inference

The [AlphaGenome-PyTorch revision recorded in NB07](https://github.com/genomicsxai/alphagenome-pytorch/commit/72268c011) requires Python 3.12 or later. For the historical Head and LoRA training commands, install a CUDA/NCCL build of PyTorch on a Linux host with two GPUs, then run the dependency command above and install the pinned revision in that environment.

```bash
python -m pip install 'alphagenome-pytorch @ git+https://github.com/genomicsxai/alphagenome-pytorch.git@72268c011'
```

Use `model_fold_0.safetensors` from [the `gtca/alphagenome_pytorch` weight repository](https://huggingface.co/gtca/alphagenome_pytorch/tree/b01c0ffa73e07c053491f3b5ea8bcf67d93b9920) at revision `b01c0ffa73e07c053491f3b5ea8bcf67d93b9920`. The recorded weight SHA-256 is `8aa6adb4cf1e6a967c0ee225e2cd16d2719f2df3c0f5e8d4c3c40b7452f1b6fe`.

## Run the benchmark

Run from the repository root. The commands below use Bash.

### 1. Prepare the Full400 manifest

```bash
python -m expression.prepare_manifest \
  --dataset-manifest data/derived/dataset_manifest.tsv.gz \
  --output data/derived/full400.tsv.gz
```

This is the filter from **NB13 Cell 15**. It keeps the input row order and selects the `train` and `val` records for 200 `random_split` genes and 200 `yri_split` genes. Each gene has 327 training and 17 validation donors. The full manifest contains 130,800 training and 6,800 validation records. These are per-gene donor splits, and a donor can appear in training for another gene.

### 2. Train Head and LoRA

Run the command once with `mode=head` and once with `mode=lora`.

```bash
mode=head
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m torch.distributed.run --standalone --nproc-per-node=2 --module expression.train \
  --manifest data/derived/full400.tsv.gz \
  --gene-manifest data/derived/gene_manifest.tsv \
  --windows data/derived/gene_windows.tsv \
  --haplotypes-dir data/derived/haplotypes \
  --weights data/models/model_fold_0.safetensors \
  --mode "$mode" --output "data/runs/full400_seed42/$mode" \
  --seed 42 --validation-seed 42 --lr 1e-4 --weight-decay 1e-3 \
  --single-weight 0.01 --pairs-per-gpu 1 --accumulation 4 \
  --max-updates 20000 --warmup-updates 200 --validate-every 4000 \
  --checkpoint-every 500 --log-every 50 --val-batch-size 4
```

The driver uses the Full400 sampling and training code from `nb13_full400_v1/train.py` and `core.py` with the settings from `nb14_full400_parallel.sbatch`. Both arms optimize pairwise MSE plus 0.01 times single-donor MSE in FP32. The Head arm freezes the backbone. LoRA uses rank 8 adapters on `q_proj` and `v_proj`, with alpha 16 and the same initial expression head. The reported runs selected update 20,000 by validation all-pairs MSE.

Both modes check the 131,072 bp diploid windows and record the SHA-256 of the training and validation HDF5 files. For parallel jobs, optionally reuse the [HDF5 fingerprint preflight](../data_preparation/README.md#optional-hdf5-fingerprint-preflight) with `--haplotype-fingerprints data/derived/haplotype_fingerprints.json`.

`last.pt` saves the training state together with the selected best checkpoint and its validation predictions. Use `--stop-after` to save progress at a given update within the original training budget. The validation schedule stays fixed across the pause. Use `--resume` with the same inputs, training settings, and trainer source. Identical input files can move to new paths. Resuming restores `best.pt`, `best_val_predictions.tsv`, and `best_validation.json` from the committed state. If a stop skipped a scheduled validation, resuming validates the saved update first, including when it was the final update. An interrupted startup with only `config.json` restarts from update zero.

### 3. Fit v3 Ridge

```bash
python -m expression.ridge \
  --manifest data/derived/full400.tsv.gz \
  --windows data/derived/gene_windows.tsv \
  --haplotypes-dir data/derived/haplotypes \
  --vcf-dir data/raw \
  --output data/runs/ridge_maf05/validation_predictions.tsv
```

The runner implements the `ridge_maf05` arm of `nb15_linear_baselines_v3/run_baselines.py`. It derives diploid ALT dosages from biallelic cis-SNVs in the same 131,072 bp windows and checks them against HDF5 sequences. The 13 Ridge penalties range from 0.01 to 10,000. Each gene uses five shuffled training-only folds with seed 42. Each fold fits its own MAF filter (≥ 0.05) and scaler. The penalty minimizes mean fold MSE, with ties going to the larger penalty, and the model is refit with all 327 training donors before scoring the 17 validation donors.

Ridge checks the source VCF's SHA-256 once per chromosome when it is recorded in the HDF5. For archived NB08 files without a digest, it checks dosage for every train and validation donor and checks for variable sites missing from the VCF. Keep each VCF and index fixed during the run. The prediction table records the SHA-256 of its Full400 manifest and window table.

### 4. Recompute the comparison

```bash
python -m expression.compare_validation \
  --manifest data/derived/full400.tsv.gz \
  --head data/runs/full400_seed42/head/best_val_predictions.tsv \
  --lora data/runs/full400_seed42/lora/best_val_predictions.tsv \
  --ridge data/runs/ridge_maf05/validation_predictions.tsv \
  --output data/runs/full400_validation.tsv
```

The scorer aligns each model's gene, donor, group and label against the Full400 validation manifest. Keep each best prediction table beside its `best.pt` and `best_validation.json`. The scorer verifies the model, update and file hashes for best exports, including renamed and gzip-compressed copies. When both best exports record training inputs, it checks that Head and LoRA share the training manifest, windows, weights and HDF5 files.

Each recorded training manifest must match the supplied Full400 manifest. The scorer compares the Ridge window digest with any window digests recorded for the sequence runs. Archived Ridge tables without digests still use validation-record and label alignment. Older Head and LoRA tables without checkpoint or model tags take their model names from the command-line arguments.

The training log and scorer both use the NB15 mean within each group. A gene with constant predictions contributes zero, and a gene with constant validation targets is excluded. Each scored gene has equal weight.

## Unseen-gene expression evaluation

NB15 evaluated the fixed NB14 Head and LoRA checkpoints on 670 genes across seven chromosomes held out of fine-tuning. The evaluation uses all 421 donors per gene. Mean within-gene Pearson r is **0.048090 for Head** and **0.043512 for LoRA**. The Full400 seen-validation comparison used 17 donors per gene. [Saved unseen670 evaluation](../results/nb15_saved_unseen670.tsv)

Generate the [five-population labels](../data_preparation/README.md#five-population-donor-labels) before running. The evaluator checks disjoint training and test chromosomes and replays saved validation predictions from two genes in each seen group before processing the test genes. It hashes the chromosome HDF5 files, reads through those same handles, and checks for edits to the open files before publishing gene predictions. Each completed gene carries the evaluation protocol digest so continuation and final aggregation can verify its checkpoint and inputs. Use a fresh output directory for runs created before the per-gene digest was added.

```bash
mode=lora
python -m expression.evaluate_unseen \
  --dataset-manifest data/derived/dataset_manifest.tsv.gz \
  --full400-manifest data/derived/full400.tsv.gz \
  --windows data/derived/gene_windows.tsv \
  --haplotypes-dir data/derived/haplotypes \
  --donor-population data/derived/donor_population.tsv \
  --weights data/models/model_fold_0.safetensors \
  --mode "$mode" --run-dir "data/runs/full400_seed42/$mode" \
  --output "data/runs/unseen670/$mode" --device cuda
```

Run with `mode=head` and `mode=lora`. To shard the original-scale evaluation, run the same command with `--shards 8` and each `--shard` from 0 to 7 for a model. Workers can share the [HDF5 fingerprint preflight](../data_preparation/README.md#optional-hdf5-fingerprint-preflight). After the current jobs stop, the same output directory can resume with a different shard count. When all genes are present, the evaluator writes `summary.tsv`, `gene_metrics.tsv`, and `test_predictions.tsv.gz` with `evaluation.json`. With the trusted original NB14 checkpoint format, add `--archived-nb14` and supply the original Full400 manifest bytes, `best.pt`, validation predictions, and pretrained weights.

## Correct-donor matching

The NB16 control holds predictions fixed and exchanges them within each gene and population. It computes the exact expected Pearson score and Single MSE over these exchanges. The matching gain is the observed score minus the expected score. Uncertainty uses the original 10,000 paired chromosome bootstrap draws and leave-one-chromosome-out ranges. LoRA's matching gain relative to Head increases on the seen validation groups, and the corresponding unseen difference spans zero. [Saved matching results](../results/nb16_saved_matching.tsv)

```bash
python -m expression.matching_control --evaluation unseen_test \
  --manifest data/derived/dataset_manifest.tsv.gz \
  --windows data/derived/gene_windows.tsv --donor-population data/derived/donor_population.tsv \
  --head data/runs/unseen670/head/test_predictions.tsv.gz \
  --lora data/runs/unseen670/lora/test_predictions.tsv.gz \
  --output data/runs/matching/unseen_test
```

Keep each unseen prediction file next to its `evaluation.json`. The unseen comparison checks the supplied dataset manifest and windows, the test HDF5 fingerprints, and the shared Full400 training inputs. For the seen control, use `--evaluation seen_val`, the Full400 train/validation manifest, and the two `best_val_predictions.tsv` files next to their `best.pt` and `best_validation.json` from the current trainer. The comparison verifies the shared training inputs using that metadata. Add `--ridge` or `--elasticnet` with the corresponding v3 prediction table to include those models in the seen comparison. The archived NB16 summary records the historical pairing results.

## Frozen fusion on seen test pairs

NB18 used fixed Head and LoRA predictions and common-SNV Ridge and Elastic Net on 30,800 seen-gene test pairs, 77 per gene. The fusion layer was cross-fitted by donor during development. The final coefficients were fit on the development records and frozen for test evaluation. LoRA fusion raised mean within-gene Pearson by 0.0025–0.0054 across the four comparisons to calibrated linear baselines. All four chromosome-bootstrap intervals for Single MSE gain include zero. This analysis motivates the targeted transfer test in NB19. [Saved fusion results](../results/nb18_saved_fusion.tsv) · [Additional archived evidence](../results/README.md)

## Local regression tests

Run the expression tests from the repository root in a Python environment with PyTorch and the Ridge dependencies.

```bash
python -m unittest discover -s expression/tests -v
```
