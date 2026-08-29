# SeRMS TKDE Major-Revision Reproducibility Package

Final synchronization: 2026-08-29

This directory accompanies the major revision of **Semantic-Regularized Multi-Granularity Spatial Representation Learning for Next POI Recommendation (SeRMS)**. The repository root preserves the submission-era implementation. This directory contains the audited final executable identity, common evaluation protocol, baseline provenance, final result tables, selected per-seed receipts, figure provenance, and runtime evidence used by the revised manuscript and response letter.

## Final SeRMS prediction path

The final result-producing path is:

1. MLGE uses fixed p4/p5/p6 coordinate-aligned Geohash-prefix representations;
2. a causal prefix-only Transformer encodes the observed trajectory;
3. DIN applies K=4 routed hidden-space residual adaptation;
4. the shared POI classifier produces base candidate scores;
5. SDSM adds query-conditioned candidate-category calibration with `beta_sem=0.2`;
6. TPM adds a training-history personalized log-lift prior with `beta_hist=0.4` and `gamma=25`.

The final headline Transformer uses random initialization. Pythia initialization and offline Pythia semantic encoding are separate attribution analyses rather than requirements of the headline configuration.

## Audited source identities

The final run audit records the following sealed source hashes:

- trainer: `60bb8b717c027556ba40b7c1db30119e032819504b8358e9f33ef0d7ea90d26b`
- evaluate-only evaluator: `94ce3578dc04e338d8166e6499335bb8adc13ba213be77456d28b1afef581221`
- causal core: `207ac31490bec596009ea520829269fdb97559c51937770bc7d3427e90c61245`
- DIN core: `56b786a9431e6d376f156eae89e3ac17db70a215b668d916a33130f7ddca242d`

For anonymous release, the public trainer and evaluator copies replace only the submission-machine root path with repository-relative/environment-based root resolution. Their public hashes are `5d1bf1da9e398636bc0f698e460bc615fc3d2df39c2b1bc3c016413b5070180c` and `5f9aedc6315ce0a174fd3ef493db85c5c6b152a5b9a73e673d70e71a9ae9d230`, respectively. The causal core and DIN core remain byte-identical to the audited versions. `portable/train.py` and `portable/evaluate.py` provide repository-root-aware launchers without changing the model, loss, or evaluation logic.

## Evaluation protocol

- Complete sessions are assigned chronologically to train/validation/test partitions.
- Checkpoint selection uses train/validation only.
- Held-out test evaluation occurs after checkpoint selection.
- Accuracy@K uses the complete candidate POI catalog.
- MRR is exact reciprocal rank over the complete candidate POI catalog and is not truncated at top-K.
- The final main table reports three-seed mean±sample standard deviation for every row.

Dataset split identities and file hashes are in `audit/dataset_split_manifest.csv`.

## Final baseline evidence

The final 19-baseline provenance registry is:

- `audit/final_baseline_provenance_20260829.md`

The frozen publication values are mirrored in:

- `audit/final_main_table_20260829.csv`

Important implementation disclosures include:

- `MobilityLLM^A` is a three-seed causal task-aligned row. It uses observed `X_tau` only, `uses_native_Y_tau=False`, zero skipped held-out queries, and exact full-catalog MRR. Its per-seed final results are in `audit/mobilityllm_final_three_seed_20260829.csv`.
- ASTHL and DCHL remain marked `A`. Their source-pinned released scorers are user-level and do not consume the current-session prefix.
- LSTPM, Flashback, MTNet, ASTHL, and DCHL are tied to pinned released-source identities listed in the final provenance registry.
- The A@K tie audit summary is in `audit/a_at_k_tie_audit_summary_20260828.csv`. The two cutoff-changing queries found in 132 adapted runs do not change any displayed main-table cell at manuscript precision.

## Design and mechanism evidence

- `audit/din_lambda_fixed_dropout_20260828.csv` records the corrected WEE `lambda_DIN` diagnostic with expert dropout fixed at 0.1.
- `audit/case_provenance_summary.csv` records the final Fig.7/Fig.9/Fig.10/Fig.11 case identities and explicitly removes the disputed legacy Fig.11 rank comparison from final use.
- `audit/final_figure_provenance_20260829.csv` records the final scientific-figure filenames and hashes.
- `audit/serms_gow_runtime_benchmark_20260829.json` records the final-source GOW evaluate-only runtime benchmark used in RQ4.

## Computational-footprint receipt

The GOW benchmark uses the final-source Full model on an NVIDIA GeForce RTX 3090, validation queries only, after 10 warm-up batches:

- 20,902 measured queries;
- 0.296 ms/query;
- approximately 3,377 queries/s;
- 4.69 GiB peak CUDA allocation;
- 78.68M forward-active trainable parameters;
- 2.70M mobility-specific parameters (3.44%).

This is a hardware/protocol-specific footprint measurement, not a cross-baseline latency ranking.

## Directory guide

- `exact_source/`: final SeRMS source copies; trainer/evaluator have path-only anonymization, while causal core/DIN remain byte-identical to the audited source.
- `SeRMS_fixed/`: support modules needed by the audited executable.
- `portable/`: repository-root-aware training/evaluation launchers.
- `baselines/`: strict common-interface baseline evaluator utilities included in the original audit package.
- `receipts/`: lightweight strict-baseline receipts from the audit package.
- `audit/`: final protocol, provenance, results, case evidence, tie audit, and runtime records.
- `params/pythia-70M/config.json`: architecture configuration used where required by the compatible Transformer implementation.

## Example training command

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

Dataset redistribution remains subject to the original dataset licenses. The repository includes only material that can be redistributed under the existing project setup.
