# SeRMS: Semantic-Regularized Multi-Granularity Spatial Representation Learning for Next POI Recommendation

## Requirements

### Environment

- Python >= 3.8
- PyTorch >= 1.12.0
- CUDA >= 11.3 (for GPU acceleration)

### Dependencies

Install the required packages:

```bash
pip install -r requirements.txt
```

## Project Structure

```
SeMRS_code/
├── config/                          # Configuration files
│   └── MobilityLLM_bkc_POI.conf    # Brightkite config
├── data/                            # Data directory
│   └── new_datasets/               # Preprocessed datasets
├── model/                           # Model implementations
│   ├── SeRMS.py                    # Main SeRMS model
│   ├── SDSM.py                     # Statistics-Driven Semantic Mapper
│   ├── SpatialEncoder.py           # MLGE spatial encoder
│   ├── llm_enhanced.py             # LLM backbone integration
│   └── ...
├── preprocess/                      # Data preprocessing
│   └── load_data.py                # Data loading utilities
├── train_SeRMS.py                   # Training script
├── utils.py                         # Utility functions
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## Datasets

We evaluate SeRMS on four widely-used LBSN check-in datasets:

| Dataset | #Users | #POIs | #Prediction Targets | #Sequence Instances |
|---------|--------|-------|---------------------|---------------------|
| Gowalla (GOW) | 5,853 | 52,032 | 413,563 | 89,900 |
| WeePlace (WEE) | 1,028 | 9,295 | 104,762 | 60,199 |
| Brightkite (BKC) | 431 | 3,554 | 44,716 | 9,707 |
| Foursquare Tokyo (TKY) | 703 | 11,177 | 60,734 | 17,478 |

### Data Preparation

Some datasets are presents in the folder.
 
## Usage

### Training

Train SeRMS on a specific dataset:

```bash
# Brightkite
python train_SeRMS.py --dataset www_BKC --device cuda:0 --batch_size 32 --epochs 100
```

## Evaluation Metrics

- **Acc@K**: Proportion of test cases where the ground-truth POI appears in top-K recommendations
- **MRR**: Mean Reciprocal Rank of the ground-truth POI

## Major Revision Reproducibility Package

The original submission implementation is preserved in the repository root. The final TKDE major-revision reproducibility package is available under [`revision_202608/`](revision_202608/README.md).

The synchronized 2026-08-29 package includes the final SeRMS executable identities, three-seed Overall Performance table, method-level baseline provenance and adaptation notes, final MobilityLLM three-seed results, dataset/split hashes, figure provenance, mechanism-control summaries, and the final-source computational-footprint receipt. Exact MRR is computed over the complete candidate catalog, with validation-only model selection followed by held-out evaluate-only testing.

