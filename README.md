# FDAM-UL: Federated Drift-Aware Machine Unlearning

A framework for removing specific data from a federated model when the data distribution changes over time (concept drift). Built for network intrusion detection across multiple Security Operations Centres (SOCs).

**Authors:** Godala Ashritha, Gokul S, Harini B, Dhruvi Jhajhri


## The problem

GDPR Article 17 says users can ask for their data to be forgotten. In federated learning the server never sees raw data, so it cannot just retrain on a cleaned dataset. Concept drift makes this harder: existing federated unlearning methods assume the data never changes, so they cannot target one time window.

## Our approach: drift-segmented checkpointing

1. Train with FedProx across SOC clients.
2. Detect drift with ADWIN and save a model checkpoint at every drift boundary.
3. On an unlearning request for time window T, roll back to the checkpoint saved just before T.
4. Apply Gradient Ascent + Elastic Weight Consolidation (GA+EWC) on the forget set.
5. Continue training on all later windows, untouched.
6. Verify with FS, RS, MIA and epsilon against null-calibrated thresholds.

## Pipeline

| Module | What it does | File |
|---|---|---|
| 1. Federated training | FedProx, Dirichlet non-IID splits | `federated.py`, `data.py` |
| 2. Drift detection | ADWIN on the error stream, KS-test for severity | `drift.py` |
| 3. Checkpoint manager | Saves model state at each drift boundary | `experiments_clean.py` |
| 4. Unlearning | GA+EWC after rollback | `unlearn.py` |
| 5. Verification | FS, RS, MIA AUC, epsilon | `verify.py` |

## Repository structure

```
FDAM-UL/
├── data/
│   ├── cicids2017_csv/          # original CICIDS2017 CSVs (not included)
│   └── unsw_nb15_csv/           # original UNSW-NB15 CSVs (not included)
├── federated.py                 # SOCClient, FederatedServer (FedProx + FedAvg)
├── data.py                      # Dirichlet client split
├── drift.py                     # SimpleADWIN, KS drift magnitude
├── unlearn.py                   # GA+EWC and other unlearning methods
├── verify.py                    # FS, RS, confidence-based MIA, epsilon
├── rebuild_cache.py             # builds CICIDS2017 cache (day-ordered)
├── rebuild_unsw_final2.py       # builds UNSW-NB15 cache (File 1, 4 temporal chunks)
├── experiments_clean.py         # main experiment, null calibration, node sensitivity
├── baseline_comparison.py       # No Unlearning vs Naive Full Client vs FDAM-UL
├── ewc_ablation.py              # lambda and steps ablation
├── node_sensitivity_extended.py # 3 to 8 SOC clients, plots FS/RS/MIA
└── *.csv, *.png                 # saved results and figures
```

## Datasets

Both datasets come from their official sources. Download them yourself and place the CSVs under `data/`.

| | CICIDS2017 | UNSW-NB15 |
|---|---|---|
| Source | Univ. of New Brunswick, unb.ca/cic/datasets | Univ. of New South Wales, research.unsw.edu.au |
| Rows used | 26,120 | 7,097 |
| Features | 78 (none dropped) | 40 (none dropped) |
| Classes | 15 | 9 |
| Segments | 5 (Monday to Friday) | 4 (temporal chunks of File 1) |
| KS drift between segments | 0.17 to 0.31 | 0.12 to 0.58 |

**Important notes**

- Row order is preserved. Shuffling the data removes the drift, and ADWIN then correctly finds nothing.
- UNSW-NB15 Files 2 to 4 have empty `attack_cat` labels. Only File 1 has class labels, so we split File 1 into 4 chunks by row order (PCAP capture order).

## Setup

```bash
git clone https://github.com/Ashritha-Godala/FDAM-UL.git
cd FDAM-UL
pip install numpy pandas scipy scikit-learn matplotlib
```

The model is a two-layer MLP written in plain NumPy. No PyTorch needed.

**Before you run:** several scripts contain a hardcoded path, `sys.path.insert(0, r'C:\Users\ASHRITHA\FDAM-UL')`. Change it to your local folder. The data paths in `rebuild_cache.py` and `rebuild_unsw_final2.py` also need updating.

## How to run

Run in this order:

```bash
# 1. Build the temporal caches (one time)
python rebuild_cache.py
python rebuild_unsw_final2.py

# 2. Main experiment: null calibration, 5 seeds, 5 vs 7 clients
python experiments_clean.py

# 3. Baseline comparison: 3 methods x 5 seeds x 2 datasets
python baseline_comparison.py

# 4. EWC ablation: lambda and steps
python ewc_ablation.py

# 5. Node sensitivity: 3 to 8 clients, saves a graph
python node_sensitivity_extended.py
```

Step 1 writes `cicids_X.npy`, `cicids_y.npy`, `cicids_days.npy`, `unsw_X.npy`, `unsw_y.npy` and `unsw_files.npy`. Every experiment reads from these.

## Default settings

| Setting | Value |
|---|---|
| Clients | 5 SOCs, Dirichlet(alpha = 0.5) |
| FedProx | mu = 0.01, lr = 0.08, 4 rounds per segment, 3 local epochs |
| ADWIN | delta = 0.05, max window = 400 |
| GA+EWC | lambda = 50, steps = 20, lr = 0.03 |
| Seeds | 42, 123, 456, 789, 1024 |
| Null calibration | 20 trials per dataset |

## Metrics

- **FS (Forgetting Score):** `(acc_before - acc_after) / acc_before` on the forget set. 1.0 means fully forgotten.
- **RS (Retention Score):** `acc_retain_after / acc_retain_before`. Above 1.0 means retained accuracy improved.
- **MIA AUC:** confidence-based membership inference. We use max softmax probability, not loss. Loss-based MIA gives a trivial 1.0 when accuracy on the forget set is 0 (loss becomes infinite).
- **Epsilon:** L2 distance between the unlearned and original parameters. This is an empirical measure, **not** a formal differential privacy bound.

A run is certified when FS and RS both pass thresholds calibrated from 20 random-noise trials (null mean plus or minus 2 standard deviations). MIA is reported as a diagnostic and does not gate certification.

## Results

**Main experiment (5 seeds)**

| Dataset | FS | RS | MIA | Certified |
|---|---|---|---|---|
| CICIDS2017 | 1.000 ± 0.000 | 0.983 ± 0.039 | 0.729 ± 0.178 | 60% |
| UNSW-NB15 | 1.000 ± 0.000 | 1.082 ± 0.037 | 0.741 ± 0.136 | 80% |

**Baseline comparison (5 seeds)**

| Dataset | Method | FS | RS |
|---|---|---|---|
| CICIDS2017 | No Unlearning | 0.000 ± 0.000 | 1.000 ± 0.000 |
| CICIDS2017 | Naive Full Client | 1.000 ± 0.000 | 0.975 ± 0.062 |
| CICIDS2017 | **FDAM-UL** | **1.000 ± 0.000** | 0.983 ± 0.039 |
| UNSW-NB15 | No Unlearning | 0.000 ± 0.000 | 1.000 ± 0.000 |
| UNSW-NB15 | Naive Full Client | 0.923 ± 0.154 | 1.047 ± 0.104 |
| UNSW-NB15 | **FDAM-UL** | **1.000 ± 0.000** | 1.082 ± 0.037 |

Naive full-client removal drops to FS = 0.615 on one UNSW seed (456).

**Other experiments**

- **Node sensitivity (3 to 8 clients, 3 seeds):** FS = 1.000 at every client count on both datasets.
- **EWC ablation (seed 42):** FS = 1.000 for lambda in {10, 30, 50, 100} and steps in {10, 15, 20, 25}.

Per-run numbers are in the CSV files in this repo.

## How to read these results

- **FS = 1.000 ± 0.000 is structural.** The forget class on CICIDS2017 appears only in the Friday segment, so rolling back to the Thursday checkpoint gives a model that never saw it. The zero standard deviation reflects this, not luck.
- **MIA varies (0.43 to 0.95) even when FS = 1.000.** MIA picks up the confidence gap between the forgotten class and retained classes. It does not show that the model still knows the forgotten data.
- **RS above 1.0 on UNSW-NB15** happens because removing the forgotten class reduces confusion with other classes.
- **CICIDS2017 seed 123 fails the RS threshold (0.918).** This comes from an uneven Dirichlet split for that seed.

## Limitations

- No formal (epsilon, delta)-differential privacy guarantee. Epsilon here is an L2 distance. Formal certification is future work.
- UNSW-NB15 uses File 1 only (7,097 rows), because the other files have no class labels.
- Drift in both datasets is abrupt, between days or chunks. Gradual drift is not tested.
- Node sensitivity uses 3 seeds, and the EWC ablation uses one seed (42).
- The forget class is chosen by accuracy and concentration in the target segment, which suits classes confined to one segment.

## Future work

- Formal differential privacy certification.
- Deeper models and heterogeneous client architectures.
- Gradual and recurring drift.
- Larger federations on real SOC traffic.
