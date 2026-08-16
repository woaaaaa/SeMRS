# Audit artifact contract for the SeRMS revision

Every reportable run should expose the following files. The purpose is to let a reviewer trace a number from data identity to final metric without relying on prose.

## 1. `run_manifest.json`
Required fields:
- protocol version
- dataset and method/variant
- random seed
- exact command/configuration
- candidate-catalog size
- train/validation/test file SHA-256 values
- initial-parameter SHA-256 when applicable
- parameter count
- checkpoint-selection metric
- `test_loaded=false` during training/model selection

## 2. `causal_invariance.json`
Three output-level checks:
- future mutation: changing trajectory positions after the tested prediction cannot change its logits
- equivalent prefix: explicit prefix truncation reproduces the same logits
- padding invariance: changing padded positions does not change valid-query logits

All reportable causal runs must pass the declared numerical tolerances.

## 3. `training_complete.json`
Required fields:
- best epoch selected on validation only
- complete validation metrics
- checkpoint filename
- checkpoint SHA-256
- diagnostic flag (must be false for reportable results)

## 4. held-out evaluation record
The held-out test is evaluated only after the run identity and checkpoint are frozen. The evaluation record should contain:
- checkpoint SHA-256
- test-file SHA-256
- exact full-candidate MRR and ranking metrics
- number of evaluated queries
- per-query reciprocal-rank artifact SHA-256 when released

## 5. baseline provenance registry
For every baseline the package records whether it is an audited common-interface rerun, a broader adapted rerun, or an auxiliary official-repository-faithful check. Adapted methods are marked `A` in the broad comparison and their material interface/architecture changes are disclosed instead of being described as unchanged official code.

## 6. metric-definition rule
- strict audited common-interface comparison: exact full-candidate MRR
- broad legacy-compatible comparison: MRR@20, because that harness retained only the top-20 predictions before reciprocal-rank computation

The two quantities are never mixed under one label.
