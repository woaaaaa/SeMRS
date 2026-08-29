# Audit artifact contract for the SeRMS TKDE major revision

This package separates publication values from run-level provenance. The final displayed Overall Performance values are mirrored in `final_main_table_20260829.csv`, while the remaining files document source identity, data identity, adaptation boundaries, and evaluation semantics.

## Reportable run identity

Where run-level receipts are provided, the preferred fields are:

- protocol version;
- dataset and method/variant;
- random seed;
- source/configuration identity;
- candidate-catalog size;
- train/validation/test file SHA-256 values;
- checkpoint-selection metric;
- selected checkpoint SHA-256;
- held-out evaluation metrics and query count.

Causal SeRMS runs may additionally include future-mutation, equivalent-prefix, and padding-invariance checks.

## Evaluation boundary

- Complete sessions are split chronologically.
- Model selection uses train/validation only.
- Held-out test metrics are computed after checkpoint selection.
- Accuracy@K is evaluated over the complete candidate POI catalog.
- MRR is exact reciprocal rank over the complete candidate POI catalog, with no top-K truncation.
- The final main table reports three-seed mean±sample standard deviation for every row.

## Baseline provenance

`final_baseline_provenance_20260829.md` and `baseline_provenance_registry.csv` distinguish common-interface, source-pinned, and task/scoring-interface-adapted implementations. Rows marked `A` are not described as unchanged official implementations. Material adaptation boundaries are disclosed explicitly.

Important final disclosures include:

- MobilityLLM is a three-seed `A` row using observed `X_tau` only, no native `Y_tau`, zero skipped held-out queries, and exact complete-catalog MRR.
- ASTHL and DCHL use source-pinned released user-level scorers. These scorers do not consume the current-session prefix, so the `A` marker is retained.
- LSTPM, Flashback, MTNet, ASTHL, and DCHL are associated with pinned source identities in the final provenance file.

## Auxiliary audits

- `a_at_k_tie_audit_summary_20260828.csv` records the final A@K tie check. Two cutoff-changing queries were found among 132 adapted runs, but no displayed manuscript cell changes at publication precision.
- `din_lambda_fixed_dropout_20260828.csv` records the corrected local DIN-lambda diagnostic with expert dropout fixed at 0.1.
- `serms_gow_runtime_benchmark_20260829.json` records the final-source RQ4 validation-only runtime benchmark.
- `case_provenance_summary.csv` and `final_figure_provenance_20260829.csv` bind the final qualitative cases and figure assets. The disputed legacy Fig.11 rank comparison is not used in the final response or manuscript evidence.

## Historical artifacts

Some files retained from earlier audit stages document how the revision was checked. When a historical file and a `final_*_20260829` file overlap, the explicitly final 2026-08-29 file governs the revision package.
