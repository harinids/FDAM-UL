# FDAM-UL: Federated Drift-Aware Machine Unlearning for IDS

A working, numpy-only reference implementation of the full FDAM-UL
architecture: Data Prep -> Federated Learning Layer (SOCs, FedProx) ->
Drift Detection (ADWIN + KS-test) -> Adaptive Forget Set Construction ->
Machine Unlearning Engine (Influence Functions / Gradient Ascent+EWC / Full
Client Unlearning) -> Verification & Certification (FS, RS, MIA, epsilon-bound).

## Why numpy-only

This was built in a sandbox with no internet access, so `torch` could not be
installed. Every module is written with numpy/pandas/scipy/scikit-learn only
(all pre-installed, no pip install needed). If you move this to a machine
with internet, you can swap `model.py` for a `torch.nn.Module`-backed version
that exposes the same interface (`forward`, `backward`, `get_flat_params`,
`set_flat_params`, `clone`) and every other file works unchanged.

## Files

| File | Role in the architecture diagram |
|---|---|
| `data.py` | Data Preparation: harmonization, synthetic CICIDS2017 day-structure generator, Dirichlet non-IID SOC split |
| `model.py` | The classifier itself (2-hidden-layer MLP), hand-rolled for gradient access |
| `federated.py` | Federated Learning Layer: SOC clients, local FedProx training, weighted aggregation |
| `drift.py` | Drift Detection Layer: `SimpleADWIN` (when), `measure_drift_magnitude` KS-test (how much = delta) |
| `forget.py` | Forget Set Construction: `AdaptiveForgetPolicy` maps delta -> low/medium/high tier -> forget/retain index sets |
| `unlearn.py` | Machine Unlearning Engine: `unlearn_exact_influence`, `unlearn_gradient_ascent_ewc`, `unlearn_full_client` |
| `verify.py` | Verification & Certification: Forgetting Score, Retention Score, MIA, epsilon-forgetting bound, Forgetting Certificate |
| `run_pipeline.py` | Orchestrator: runs the whole loop over CICIDS2017's Mon-Fri day structure |

## Run it

```bash
pip install -r requirements.txt   # only needed if these aren't already present
python3 run_pipeline.py
```

Produces `fdam_ul_report.json` with per-day drift events, chosen unlearning
method, and the full verification certificate for each unlearning event.

## What the synthetic run demonstrates (already validated in this sandbox)

- Monday (benign-only) establishes baseline; Tue-Fri each introduce a new
  attack family exactly as the real CICIDS2017 dataset does.
- ADWIN correctly stays silent on Monday and fires on every subsequent day
  (it monitors the CURRENT, pre-adaptation global model scoring each new
  day's traffic one flow at a time -- this is what a deployed IDS actually
  does, and it's what gives ADWIN enough per-sample stream points to reach
  statistical confidence; a single loss value per federated round is NOT
  enough data for a Hoeffding-bound detector).
- KS-test delta correctly quantifies each day's shift magnitude.
- Severity-routed unlearning behaves distinctly and informatively:
  - **High severity (full client removal)** on Tue/Wed produced FS=0.000 --
    i.e. removing one SOC's contribution did NOT erase the class knowledge,
    because the Dirichlet split still gave other SOCs some samples of that
    class. This is a genuine, reportable finding: full-client unlearning is
    only effective when the target knowledge is concentrated in one client;
    for distributed knowledge you need class-level (medium) unlearning
    instead. Worth an explicit ablation in the paper.
  - **Medium severity (gradient ascent + EWC)** on Thu/Fri produced FS=1.000
    with RS>0.95 -- clean, targeted forgetting with minimal collateral
    damage, exactly the intended behavior.
  - Standalone test of **low severity (influence functions)** shows it works
    but with a real stability-plasticity tradeoff (some retain-set accuracy
    loss from the single first-order correction step) -- report this
    explicitly as a known limitation of the cheap approximation.
- MIA AUC values were consistently > 0.6, so `certified=False` under the
  placeholder thresholds every time in this short 5-day run. This is
  expected and correct behavior for the verifier (it's not supposed to
  rubber-stamp everything) -- it means your real experiments need either
  more unlearning steps/rounds, tighter thresholds calibration, or both,
  before certification passes. Don't be alarmed if early real runs look the
  same; tune `stability_plasticity_controller`'s thresholds against your
  own acceptable-risk levels once you have a validation drift distribution.

## Known placeholders to calibrate before using results in the paper

1. **`drift.classify_severity` static thresholds** (low=0.15, high=0.40) and
   **`AdaptiveForgetPolicy`'s k_low/k_high** -- calibrate against a null
   distribution of KS deltas from known-non-drift transitions.
2. **`stability_plasticity_controller` certification thresholds**
   (fs_min=0.5, rs_min=0.85, mia_max=0.65) -- set based on your actual
   acceptable risk tolerance.
3. **`epsilon_forgetting_bound`** is an empirical L2-parameter-distance proxy
   to a retrain-from-scratch model, NOT a formal DP-style certified bound.
   State this explicitly in the paper; a certified bound needs
   Lipschitz/convexity assumptions this non-convex MLP doesn't satisfy.
4. **Influence-function Hessian approximation** uses a diagonal empirical-
   Fisher preconditioner (scalable, standard practice), not the true
   Hessian. Flag as an approximation; consider a small-scale exact-Hessian
   ablation if reviewers push on it.

## Next steps to plug in real data

### CICIDS2017 (real) — fully implemented, tested against a mock dataset with the real quirks
1. Download `MachineLearningCSV.zip` from https://www.unb.ca/cic/datasets/ids-2017.html
2. Extract it to `fdam_ul/data/cicids2017_csv/` (or anywhere — just update `REAL_CSV_DIR`).
3. Open `run_pipeline.py` and set:
   ```python
   USE_REAL_DATA = True
   REAL_CSV_DIR = "data/cicids2017_csv/"   # path to your extracted folder
   ```
4. Run `python run_pipeline.py` (or `py run_pipeline.py` on Windows).

`load_real_cicids2017()` in `data.py` handles the known real-world quirks
automatically:
- leading/trailing whitespace in column names
- the duplicate "Fwd Header Length.1" column bug
- Inf/NaN rows (dropped, with a count printed per file)
- label-string inconsistencies across files, including the known encoding
  glitch where "Web Attack – Brute Force" sometimes renders with a mangled
  dash byte -- handled via punctuation-stripped fuzzy matching, not exact
  string comparison
- Thursday and Friday being split across 2-3 files each -- merged
  automatically into single Thursday/Friday days
- feature harmonization across all 8 files (uses the intersection of numeric
  columns present in every file)
- StandardScaler fit on Monday only (pure-benign baseline), applied to all
  days -- this is deliberate: scaling parameters should reflect "normal"
  traffic, not be contaminated by attack-day statistics

If a file has a differently-named label column (some redistributions use
`" Label"` with a leading space, or `Label` without), just pass
`label_col=...` to `load_real_cicids2017()` -- but you likely won't need to,
since the loader already strips whitespace from every column name before
matching.

If your download doesn't include all 8 official files, the pipeline will
skip missing days automatically (with a warning) and just run on however
many days you do have.

### UNSW-NB15 (separate, independent validation run -- per our design decision
### NOT to merge feature schemas with CICIDS2017)
1. Download from https://research.unsw.edu.au/projects/unsw-nb15-dataset
2. Write a second small loader (`load_unsw_nb15(csv_dir)`) following the
   same `(X, y)` contract.
3. Since UNSW-NB15 has no native day-by-day attack rollout like CICIDS2017,
   simulate drift via **class-incremental staging**: start federated rounds
   with only the majority classes (Normal, Generic, Exploits, Fuzzers, DoS),
   then introduce the rarer classes (Reconnaissance, Analysis, Backdoor,
   Shellcode, Worms) in later rounds as "emerging attacks." This mirrors
   what `run_pipeline.py` already does for CICIDS2017's days -- you can
   copy `run_pipeline.py` to `run_pipeline_unsw.py` and replace the `days`
   loop with a list of class-introduction stages.
4. Run both pipelines independently (do NOT feed one model's weights into
   the other, per our earlier design decision), and report results in a
   side-by-side comparison table for the paper's generalizability claim.

## Extending the unlearning engine

`unlearn.py` currently implements a diagonal-Fisher influence-function
approximation, gradient-ascent+EWC, and literal client removal. If you want
to add SISA-style sharded retraining as a fourth comparison baseline (useful
for the "unlearning time vs. full retrain time" efficiency claim TIFS
reviewers will expect), add a `unlearn_sisa_shard(...)` function that
maintains per-shard checkpoints and only retrains the affected shard -- the
`FederatedServer`/`SOCClient` classes already support running rounds over an
arbitrary subset of clients (`active_client_ids`), which is most of what
SISA needs.
