# Archived results

These tables record notebook outputs at the displayed precision. The rerun entry points use the inputs and commands in the [expression guide](../expression/README.md) and [motif transfer guide](../motif_transfer/README.md).

| Table | Scope and source | Rerun entry point |
| --- | --- | --- |
| [Full400 validation](full400_saved_validation.tsv) | Head, LoRA, and common-SNV Ridge on the same validation records. NB16 Cell P2-3. | `expression.compare_validation` |
| [Unseen670 expression](nb15_saved_unseen670.tsv) | Frozen NB14 Head and LoRA on 670 genes from held-out chromosomes. NB15 unseen670 evaluation output. | `expression.evaluate_unseen` |
| [Correct-donor matching](nb16_saved_matching.tsv) | Matching gains and chromosome resampling on seen validation and unseen test records. NB16 Cells P2-5 and P2-7. | `expression.matching_control` |
| [Frozen fusion](nb18_saved_fusion.tsv) | LoRA fusion relative to calibrated common-SNV Elastic Net and Ridge on seen test pairs. NB18 Part 3. | Archived analysis |
| [Motif transfer](nb19_saved_transfer.tsv) | Synthetic-target prediction and readout-span comparison. NB19 Cells 19 and 31. | `motif_transfer.train` |
| [Known-feature controls](nb19_saved_known_feature_controls.tsv) | Linear positive and locus-specific controls. NB19 Cell 10. | `motif_transfer.prepare` |
| [Motif edit responses](nb19_saved_edit_responses.tsv) | Fixed-checkpoint central and flanking edit responses. NB19 Cell 34. | `motif_transfer.probe` |

## Full400 LoRA calibration

NB15 Cell 5 and NB16 Cell 3 report the effect of subtracting a per-gene offset estimated from 64 training donors. Within-gene Pearson r stays the same. The archived table below reports single-donor validation MSE on the standardized expression labels.

| Validation group | Before calibration | After calibration | MSE reduction |
| --- | ---: | ---: | ---: |
| Random | 1.779076 | 0.968291 | 45.57% |
| Population | 1.777243 | 0.890021 | 49.92% |

## Additional analyses in the original notebooks

| Source | Evidence |
| --- | --- |
| NB10 Cells 24 and 31 | Native pretrained RNA-seq and CAGE heads on the historical validation split. Random-group mean \(r\) is 0.127868 from RNA-seq and 0.097596 from the 1,280 bp CAGE readout. |
| NB13 | The 80-gene learning-rate and loss pilots document the development of the Full400 loss. The four-configuration submissions record the intended seed comparisons. |
| NB17 Part 1 | Error decomposition by gene-mean bias and within-gene error, plus the matched common-SNV Elastic Net comparison. |
| NB19 Cells 20, 21, and 27 | Validation learning curves, held-out pair-error decomposition, and the central-versus-flanking contribution to natural motif variation. |
