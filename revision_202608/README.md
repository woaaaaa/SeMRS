# SeRMS TKDE Major-Revision Audited Reproducibility Package

This directory accompanies the major revision of **Semantic-Regularized Multi-Granularity Spatial Representation Learning for Next POI Recommendation (SeRMS)**.

The repository root preserves the submission-era implementation. This `revision_202608/` directory adds the audited final executable, baseline implementations, per-seed receipts, case provenance, and SHA-256 identities used by the revised paper and response letter.

## Final audited SeRMS executable

Protocol: `serms_four_module_official_v1`

Sealed source identities:

- `exact_source/serms_official_trainer_v1.py`: `60bb8b717c027556ba40b7c1db30119e032819504b8358e9f33ef0d7ea90d26b`
- `exact_source/evaluate_serms_four_module_checkpoint_v1.py`: `94ce3578dc04e338d8166e6499335bb8adc13ba213be77456d28b1afef581221`
- `exact_source/causal_core.py`: `207ac31490bec596009ea520829269fdb97559c51937770bc7d3427e90c61245`
- `exact_source/shared_head_din.py`: `56b786a9431e6d376f156eae89e3ac17db70a215b668d916a33130f7ddca242d`

The exact source files are kept byte-identical for audit. `portable/train.py` and `portable/evaluate.py` only replace the submission-machine filesystem root so the same code can run from a cloned repository. The canonical support dependencies are placed under `SeRMS_fixed/`, and their identities are recorded in `SHA256SUMS.txt`.

The result-producing path is:

1. MLGE: fixed p4/p5/p6 coordinate-aligned mean;
2. causal prefix-only Transformer;
3. DIN: shared-head K=4 latent residual;
4. shared POI classifier;
5. SDSM candidate-level category score (`beta_sem=0.2`);
6. TPM training-history personalized log-lift score (`beta_hist=0.4`, `gamma=25`).

The final headline Transformer is randomly initialized; therefore `params/pythia-70M/config.json` is sufficient for the architecture definition and no Pythia weight file is required for the result-producing configuration. `revision_202608/data` is a relative symlink to the repository-root `data/` directory so the submission-era public Brightkite files remain usable without duplication. Other datasets follow the same preprocessing interface and may need to be obtained/preprocessed separately according to their original licenses.

All formal training uses training/validation only for checkpoint selection. The held-out test is opened by a separate evaluate-only stage after source/checkpoint/data identities are frozen.

## Final BKC DIN result

The final audited three-seed Full-minus-w/o-DIN result is:

- seed 202761: `+0.000315063`
- seed 202762: `+0.000834711`
- seed 202763: `-0.000847606`
- mean ± sample std: **`+0.000100723 ± 0.000861397`**
- paired direction: **2/3 positive**

The revised paper therefore reports a **small positive mean DIN contribution on BKC**, with the uncertainty shown explicitly.

## Directory contents

- `exact_source/`: byte-identical preservation copies of the sealed trainer/evaluator/core/DIN sources.
- `SeRMS_fixed/`: canonical package layout plus the audited support dependencies needed by the exact trainer.
- `portable/`: path-parameterizing launchers; no model or objective logic is changed.
- `params/pythia-70M/config.json`: architecture config used by the random-initialized headline Transformer.
- `baselines/`: audited common-interface baseline implementations used by the revision package.
- `receipts/`: per-run lightweight strict baseline receipts.
- `audit/baseline_provenance_registry.csv`: faithful/adapted status and material implementation changes.
- `audit/strict_baseline_per_seed_receipts.csv`: per-seed strict baseline results.
- `audit/source_aligned_exact_mrr.csv` and `audit/audited_exact_mrr.csv`: exact-MRR trust-anchor summaries.
- `audit/dataset_split_manifest.csv`: dataset/split identities.
- `audit/mainpath_sensitivity.csv`: final-path validation sensitivity receipts.
- `audit/case_provenance_summary.csv`: representative validation-side cases used in the revision figures.
- `audit/serms_sdsm_case_top7_20260816.json`: persisted Top-7 category distributions and target-rank changes for the three strict SDSM validation cases used by Figs. 9/10; generated from the final executable with `test_loaded=false`.
- `audit/bkc_din_final_audit.csv`: final BKC Full/w-o-DIN paired three-seed result.
- `SHA256SUMS.txt`: SHA-256 for every file in this revision directory.

## Example training command

From the repository root, the included Brightkite files are available through the `revision_202608/data` symlink. For other datasets, place the preprocessed files under `data/new_datasets/` using the same naming/interface. Example:

```bash
python revision_202608/portable/train.py \
  --project_root revision_202608 \
  --dataset www_TKY \
  --seed 202761 \
  --arm full \
  --device cuda:0 \
  --model_path revision_202608/params/pythia-70M \
  --output_dir outputs/serms_official_v1
```

## Evaluation terminology

The strict trust-anchor comparison ranks the complete POI catalog and reports exact MRR. The historical broad evaluator retained only top-20 predictions before reciprocal-rank aggregation; that quantity is therefore labeled `MRR@20` in the revised manuscript rather than being mixed with exact MRR.
