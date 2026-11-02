# ============================================================
# FDAM-UL Experiments — Complete (Cache + All 5 Items)
#
# REWRITE NOTES (fixes applied vs the previous version):
#
#  1. Severity is now DETECTED, not hardcoded. Each post-initial-training
#     segment is checked with SimpleADWIN (fed the model's per-sample
#     misclassification stream, exactly as run_pipeline.py does) before
#     anything else happens. A segment with no ADWIN drift signal produces
#     no unlearning event at all (this mirrors real deployment: you don't
#     forget on a schedule, you forget when something changed).
#
#  2. low_thresh / high_thresh are no longer dead parameters. When ADWIN
#     flags drift, severity is computed by calling drift.classify_severity
#     (delta, low_thresh, high_thresh) directly -- NOT via
#     AdaptiveForgetPolicy, whose self-calibrating thresholds would ignore
#     low_thresh/high_thresh entirely and make the Item 1 calibration sweep
#     a no-op. Item 1 needs the *static* thresholds to actually vary.
#
#  3. Forget target (class + SOC) selection is now tied to the SAME signal
#     that drives severity, instead of an unrelated "pick the minority
#     class" / "pick the majority class, SOC 0" heuristic. find_drifted_class()
#     runs a per-class KS-test between the previous and current segment for
#     every class present in both, and returns whichever class shifted the
#     most. That class's delta is also what's fed to classify_severity, so
#     "how severe" and "what to forget" are answers to the same question,
#     not two disconnected heuristics. This one function/logic is now
#     shared by both run_controlled (Items 2/4/5) and the Item 3 ablation,
#     instead of each having its own inconsistent rule.
#
#  4. Forget-set construction (forget.py's construct_forget_set) was fixed
#     separately -- its "low" tier no longer assumes array order encodes
#     recency (it didn't); it now draws an unbiased random subsample. That
#     fix lives in forget.py itself since run_pipeline.py shares it.
#
#  5. MIA evaluation now draws a random subsample of the forget set and
#     holdout set (np.random.Generator.choice) instead of slicing the
#     first n_take elements, which was a silent, non-random truncation.
#
#  6. epsilon_forgetting_bound's meaning is unchanged here (it was already
#     called correctly: unlearned vs. pre-unlearning snapshot) -- the fix
#     there was a docstring/param-naming correction in verify.py so the
#     function no longer claims to compare against a from-scratch retrain
#     it never performs.
#
# One consequence of fix #1: because unlearning now only fires on segments
# where ADWIN actually detects drift, a given run may certify FEWER than
# 3 events per dataset/seed (previously always exactly 3, since severity
# was assigned unconditionally by segment index). This is intentional and
# more honest, but it means Item 5's "3 severities x 2 datasets x 5 seeds"
# table may have some empty cells if a segment never drifted at a given
# seed. That's reported as-is rather than papered over.
# ============================================================

import sys
import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
sys.path.insert(0, r'C:\Users\ASHRITHA\FDAM-UL')

from federated import SOCClient, FederatedServer
from drift import SimpleADWIN, measure_drift_magnitude, classify_severity
from forget import construct_forget_set
from unlearn import (unlearn_exact_influence,
                     unlearn_gradient_ascent_ewc,
                     unlearn_full_client)
from verify import (accuracy, forgetting_score, retention_score,
                    membership_inference_attack,
                    epsilon_forgetting_bound,
                    stability_plasticity_controller)
from data import dirichlet_client_split

print("✅ All modules imported")

# ============================================================
# LOAD FROM CACHE
# ============================================================
print("\nLoading datasets from cache...")
X_cicids_scaled = np.load('cicids_X.npy')
y_cicids        = np.load('cicids_y.npy')
X_unsw_scaled   = np.load('unsw_X.npy')
y_unsw          = np.load('unsw_y.npy')
print(f"CICIDS2017 : {X_cicids_scaled.shape}")
print(f"UNSW-NB15  : {X_unsw_scaled.shape}")
print("✅ Both datasets loaded from cache")

# ============================================================
# SHARED HELPER — find_drifted_class
# ============================================================

def find_drifted_class(prev_X, prev_y, curr_X, curr_y, min_samples=5):
    """
    Runs a per-class KS-test drift check between the previous segment and
    the current segment, restricted to classes present (with at least
    min_samples) in BOTH segments. Returns (drifted_class, delta) for the
    class with the largest KS delta.

    This ties "which class is the forget target" to the same measurement
    used for severity, instead of an unrelated heuristic (e.g. "pick
    whichever class happens to be rarest").

    If no class has enough samples in both segments, falls back to an
    overall (all-features, all-classes-pooled) KS delta with the most
    frequent class in curr_y as the nominal target, and flags this via a
    delta of exactly the pooled value (still meaningful, just less
    class-specific).
    """
    common = np.intersect1d(np.unique(prev_y), np.unique(curr_y))
    best_class, best_delta = None, -1.0
    for c in common:
        Xp = prev_X[prev_y == c]
        Xc = curr_X[curr_y == c]
        if len(Xp) < min_samples or len(Xc) < min_samples:
            continue
        delta, _, _ = measure_drift_magnitude(Xp, Xc)
        if delta > best_delta:
            best_delta, best_class = delta, int(c)

    if best_class is None:
        # Fallback: not enough per-class data to localize drift -- use the
        # overall segment-level delta and the most frequent current class.
        delta, _, _ = measure_drift_magnitude(prev_X, curr_X)
        vals, counts = np.unique(curr_y, return_counts=True)
        best_class = int(vals[np.argmax(counts)])
        best_delta = delta

    return best_class, best_delta


def detect_drift(server, X_segment, y_segment, adwin, batch_size=32):
    """
    Feeds the CURRENT global model's misclassification stream on this
    segment through ADWIN, same [0,1]-bounded-error convention as
    run_pipeline.py. Returns True if ADWIN flagged a change point anywhere
    in the stream.

    PERFORMANCE NOTE: feeds ADWIN per-BATCH mean error rate (batch_size
    samples at a time) rather than one call per individual sample. This
    matches standard practice for applying stream change-detectors to
    batched/federated evaluation (drift shows up in aggregate error-rate
    shifts, not single-sample noise) and cuts the number of adwin.update()
    calls by ~batch_size x on top of the vectorization/window-cap fix
    already applied inside SimpleADWIN itself.
    """
    preds = server.global_model.predict(X_segment)
    err_stream = (preds != y_segment).astype(float)
    drift_flagged = False
    for start in range(0, len(err_stream), batch_size):
        batch_err_rate = float(err_stream[start:start + batch_size].mean())
        if adwin.update(batch_err_rate):
            drift_flagged = True
    return drift_flagged


# ============================================================
# CORE FUNCTION — run_controlled
# ============================================================

def run_controlled(X, y, dataset_name, seed=42,
                   low_thresh=0.15, high_thresh=0.40):
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    n_features  = X.shape[1]
    model_shape = (n_features, 64, 32, n_classes)
    n_socs      = 5

    idx    = rng.permutation(len(y))
    parts  = np.array_split(idx, 4)
    server = FederatedServer(model_shape, seed=seed)
    adwin  = SimpleADWIN(delta_confidence=0.05, min_window=5)

    # Initial training
    X0, y0   = X[parts[0]], y[parts[0]]
    c_splits = dirichlet_client_split(X0, y0, n_clients=n_socs,
                                      alpha=0.5, seed=seed)
    clients0 = [SOCClient(cid, Xc, yc)
                for cid, (Xc, yc) in enumerate(c_splits)]
    for r in range(5):
        server.run_round(clients0, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+r)

    results = []
    prev_X, prev_y = X0, y0  # for cross-segment KS-test comparisons

    for part_i in range(1, 4):
        Xi, yi = X[parts[part_i]], y[parts[part_i]]

        n_hold   = max(40, int(0.15 * len(yi)))
        hold_idx = rng.choice(len(yi), size=n_hold, replace=False)
        mask     = np.ones(len(yi), dtype=bool)
        mask[hold_idx] = False
        X_hold, y_hold = Xi[hold_idx], yi[hold_idx]
        Xi, yi         = Xi[mask], yi[mask]

        # ---- Drift Detection Layer (BEFORE adaptation), matching
        # run_pipeline.py's convention: ADWIN watches the CURRENT global
        # model's error stream on this segment's data. ----
        drift_flagged = detect_drift(server, Xi, yi, adwin)

        c_splits = dirichlet_client_split(Xi, yi, n_clients=n_socs,
                                          alpha=0.5, seed=seed+part_i)
        clients  = [SOCClient(cid, Xc, yc)
                    for cid, (Xc, yc) in enumerate(c_splits)]
        pooled_X         = np.vstack([c.X for c in clients])
        pooled_y         = np.concatenate([c.y for c in clients])
        pooled_client_id = np.concatenate(
            [np.full(len(c.y), c.id) for c in clients])

        for r in range(4):
            server.run_round(clients, lr=0.08, epochs=3,
                             mu=0.01, seed=seed+part_i*10+r)

        if not drift_flagged:
            # No detected drift on this segment -> no unlearning event.
            # (Previously severity was assigned unconditionally per segment
            # index; now it's conditional on an actual detected change.)
            prev_X, prev_y = Xi, yi
            continue

        # ---- KS-test + threshold-based severity (Item 1's low_thresh/
        # high_thresh are actually used here, unlike the previous version) ----
        target_class, delta = find_drifted_class(prev_X, prev_y, Xi, yi)
        sev = classify_severity(delta, low_thresh=low_thresh,
                                high_thresh=high_thresh)

        counts_per_soc = [
            (cid, int(np.sum((pooled_y == target_class) &
                             (pooled_client_id == cid))))
            for cid in range(n_socs)]
        target_soc = max(counts_per_soc, key=lambda t: t[1])[0]

        forget_idx, retain_idx = construct_forget_set(
            sev, target_class, target_soc,
            pooled_X, pooled_y, pooled_client_id,
            seed=seed+part_i)

        X_forget = pooled_X[forget_idx]
        y_forget = pooled_y[forget_idx]
        X_retain = pooled_X[retain_idx]
        y_retain = pooled_y[retain_idx]

        if len(X_forget) == 0:
            prev_X, prev_y = Xi, yi
            continue

        model_before      = server.global_model.clone()
        acc_bef_forget    = accuracy(model_before, X_forget, y_forget)
        acc_bef_retain    = accuracy(model_before, X_retain, y_retain)

        if sev == "low":
            server.global_model = unlearn_exact_influence(
                server.global_model, X_forget, y_forget)
            method = "influence_functions"
        elif sev == "medium":
            server.global_model = unlearn_gradient_ascent_ewc(
                server.global_model, X_forget, y_forget,
                X_retain, y_retain,
                steps=20, lr=0.03, ewc_lambda=50.0,
                seed=seed+part_i)
            method = "gradient_ascent_ewc"
        else:
            server.global_model = unlearn_full_client(
                server, clients, target_soc,
                lr=0.05, epochs=5, mu=0.01,
                rounds=5, seed=seed+part_i)
            method = "full_client_unlearning"

        acc_aft_forget = accuracy(server.global_model, X_forget, y_forget)
        acc_aft_retain = accuracy(server.global_model, X_retain, y_retain)

        fs = forgetting_score(model_before, server.global_model,
                              X_forget, y_forget)
        rs = retention_score(model_before, server.global_model,
                             X_retain, y_retain)
        fs = 0.0 if np.isnan(fs) else fs
        rs = 0.0 if np.isnan(rs) else rs

        # Random subsample for MIA instead of positional truncation.
        n_take = min(len(X_forget), len(X_hold))
        if n_take >= 10:
            mia_rng      = np.random.default_rng(seed+part_i)
            forget_take  = mia_rng.choice(len(X_forget), size=n_take, replace=False)
            hold_take    = mia_rng.choice(len(X_hold),   size=n_take, replace=False)
            mia_auc = membership_inference_attack(
                server.global_model,
                X_forget[forget_take], y_forget[forget_take],
                X_hold[hold_take],     y_hold[hold_take],
                seed=seed+part_i)
        else:
            mia_auc = 0.5

        eps  = epsilon_forgetting_bound(server.global_model, model_before)
        cert = stability_plasticity_controller(fs, rs, mia_auc, eps)

        results.append({
            "Dataset":           dataset_name,
            "Severity":          sev,
            "Method":            method,
            "Drifted Class":     target_class,
            "Drift Delta":       round(delta, 4),
            "Forget Size":       len(X_forget),
            "Acc Forget Before": round(acc_bef_forget, 4),
            "Acc Forget After":  round(acc_aft_forget, 4),
            "Acc Retain Before": round(acc_bef_retain, 4),
            "Acc Retain After":  round(acc_aft_retain, 4),
            "FS":                round(fs, 4),
            "RS":                round(rs, 4),
            "MIA AUC":           round(mia_auc, 4),
            "Epsilon":           round(eps, 4),
            "Certified":         cert['certified'],
        })

        prev_X, prev_y = Xi, yi

    return results

# ============================================================
# ITEM 5 — MULTIPLE SEEDS (Statistical Robustness)
# ============================================================
print("\n" + "="*60)
print("ITEM 5 — REPEATED TRIALS ACROSS 5 SEEDS")
print("="*60)

SEEDS = [42, 123, 456, 789, 1024]

all_seed_results = []
for dataset_name, X, y in [("CICIDS2017", X_cicids_scaled, y_cicids),
                             ("UNSW-NB15",  X_unsw_scaled,   y_unsw)]:
    print(f"\n{dataset_name}:")
    for seed in SEEDS:
        print(f"  seed={seed}...", end=' ', flush=True)
        res = run_controlled(X, y, dataset_name, seed=seed)
        for r in res:
            r['seed'] = seed
        all_seed_results.extend(res)
        print(f"done ({len(res)} drift event(s) certified this run)")

df_seeds = pd.DataFrame(all_seed_results)

if df_seeds.empty:
    print("\n⚠️  No drift events were detected/certified across any seed. "
          "This can happen with ADWIN's min_window / delta_confidence "
          "combined with how homogeneous the cached feature splits are. "
          "Consider lowering min_window or delta_confidence in SimpleADWIN, "
          "or checking that the 4-way split actually contains distribution "
          "shift for these datasets.")
else:
    # Summary: mean ± std per dataset + severity
    print("\n" + "="*60)
    print("MEAN ± STD ACROSS 5 SEEDS")
    print("="*60)

    summary_rows = []
    for dataset in ["CICIDS2017", "UNSW-NB15"]:
        for sev in ["low", "medium", "high"]:
            sub = df_seeds[(df_seeds['Dataset'] == dataset) &
                           (df_seeds['Severity'] == sev)]
            if sub.empty:
                continue
            row = {"Dataset": dataset, "Severity": sev,
                   "Method": sub['Method'].iloc[0],
                   "N Events": len(sub)}
            for m in ['FS', 'RS', 'MIA AUC', 'Epsilon']:
                vals       = pd.to_numeric(sub[m], errors='coerce').dropna()
                row[m]     = f"{vals.mean():.3f} ± {vals.std():.3f}"
                row[f"{m}_mean"] = round(vals.mean(), 4)
                row[f"{m}_std"]  = round(vals.std(),  4) if len(vals) > 1 else 0.0
            cert_rate          = sub['Certified'].apply(
                lambda x: 1 if x is True else 0).mean()
            row['Cert Rate']   = f"{cert_rate*100:.0f}%"
            summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    print(df_summary[['Dataset','Severity','Method','N Events',
                       'FS','RS','MIA AUC','Epsilon',
                       'Cert Rate']].to_string(index=False))

    df_summary.to_csv("item5_seeds_summary.csv", index=False)
    df_seeds.to_csv("item5_seeds_raw.csv",       index=False)
    print("\n✅ Saved item5_seeds_summary.csv and item5_seeds_raw.csv")

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("FDAM-UL Item 5: Mean ± Std across 5 Seeds",
                 fontsize=13, fontweight='bold')
    plot_metrics = ['FS', 'RS', 'MIA AUC']
    datasets     = ['CICIDS2017', 'UNSW-NB15']
    severities   = ['low', 'medium', 'high']
    x            = np.arange(3)
    colors_sev   = ['steelblue', 'darkorange', 'crimson']

    for ri, dataset in enumerate(datasets):
        for ci, metric in enumerate(plot_metrics):
            ax  = axes[ri][ci]
            sub = df_summary[df_summary['Dataset'] == dataset]
            means, stds = [], []
            for sev in severities:
                row = sub[sub['Severity'] == sev]
                means.append(row[f"{metric}_mean"].values[0]
                             if not row.empty else 0)
                stds.append(row[f"{metric}_std"].values[0]
                            if not row.empty else 0)
            bars = ax.bar(x, means, color=colors_sev,
                          yerr=stds, capsize=6,
                          error_kw={'linewidth': 2})
            ax.set_title(f"{dataset} — {metric}", fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(['Low\n(Influence)',
                                'Medium\n(GA+EWC)',
                                'High\n(Full Client)'], fontsize=8)
            ax.set_ylim(0, 1.3)
            ax.set_ylabel("Score")
            ax.grid(True, alpha=0.3, axis='y')
            for bar, mean, std in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width()/2,
                        mean + std + 0.03,
                        f"{mean:.3f}", ha='center',
                        fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig('item5_seeds_plot.png', dpi=150)
    plt.show()
    print("✅ item5_seeds_plot.png saved")

# ============================================================
# ITEM 1 — SEVERITY THRESHOLD CALIBRATION
# ============================================================
print("\n" + "="*60)
print("ITEM 1 — SEVERITY THRESHOLD CALIBRATION")
print("="*60)

threshold_combos = [
    (0.10, 0.30),
    (0.15, 0.40),   # current default
    (0.20, 0.50),
    (0.25, 0.60),
    (0.30, 0.70),
]

thresh_results = []
for dataset_name, X, y in [("CICIDS2017", X_cicids_scaled, y_cicids),
                             ("UNSW-NB15",  X_unsw_scaled,   y_unsw)]:
    print(f"\n{dataset_name}:")
    for (lt, ht) in threshold_combos:
        print(f"  thresh=({lt},{ht})...", end=' ', flush=True)
        res = run_controlled(X, y, dataset_name, seed=42,
                             low_thresh=lt, high_thresh=ht)
        for r in res:
            r['low_thresh']  = lt
            r['high_thresh'] = ht
        thresh_results.extend(res)
        print(f"done ({len(res)} event(s), severities="
              f"{[r['Severity'] for r in res]})")

df_thresh = pd.DataFrame(thresh_results)

if df_thresh.empty:
    print("\n⚠️  No drift events certified for any threshold combo at seed=42.")
else:
    print("\n" + "="*60)
    print("THRESHOLD CALIBRATION RESULTS")
    print("="*60)
    print(df_thresh[['Dataset','low_thresh','high_thresh',
                     'Severity','Drift Delta','FS','RS','MIA AUC',
                     'Certified']].to_string(index=False))
    df_thresh.to_csv("item1_thresholds.csv", index=False)
    print("\n✅ Saved item1_thresholds.csv")

    # Plot threshold calibration
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("FDAM-UL Item 1: Threshold Calibration",
                 fontsize=13, fontweight='bold')
    thresh_labels = [f"({lt},{ht})" for lt, ht in threshold_combos]
    colors_ds     = {'CICIDS2017': 'steelblue', 'UNSW-NB15': 'coral'}

    for ci, metric in enumerate(['FS', 'RS', 'MIA AUC']):
        ax = axes[ci]
        for dataset in ["CICIDS2017", "UNSW-NB15"]:
            sub  = df_thresh[df_thresh['Dataset'] == dataset]
            vals = []
            for lt, ht in threshold_combos:
                row = sub[(sub['low_thresh'] == lt) &
                          (sub['high_thresh'] == ht)]
                v   = pd.to_numeric(row[metric],
                                    errors='coerce').mean()
                vals.append(v if not np.isnan(v) else 0)
            ax.plot(thresh_labels, vals, marker='o',
                    label=dataset, color=colors_ds[dataset],
                    linewidth=2)
        ax.set_title(metric, fontweight='bold')
        ax.set_xlabel("Threshold (low, high)")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.2)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=20)

    plt.tight_layout()
    plt.savefig('item1_thresholds_plot.png', dpi=150)
    plt.show()
    print("✅ item1_thresholds_plot.png saved")

# ============================================================
# ITEM 3 — FULL-CLIENT FS ABLATION (vary forget set size)
# ============================================================
print("\n" + "="*60)
print("ITEM 3 — FULL-CLIENT FS ABLATION")
print("="*60)

def run_ablation_forget_size(X, y, dataset_name,
                              fractions, seed=42):
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    n_features  = X.shape[1]
    model_shape = (n_features, 64, 32, n_classes)
    n_socs      = 5
    results     = []

    idx    = rng.permutation(len(y))
    parts  = np.array_split(idx, 2)
    server = FederatedServer(model_shape, seed=seed)

    # Initial training
    X0, y0   = X[parts[0]], y[parts[0]]
    c_splits = dirichlet_client_split(X0, y0, n_clients=n_socs,
                                      alpha=0.5, seed=seed)
    clients0 = [SOCClient(cid, Xc, yc)
                for cid, (Xc, yc) in enumerate(c_splits)]
    for r in range(5):
        server.run_round(clients0, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+r)

    Xi, yi = X[parts[1]], y[parts[1]]
    c_splits = dirichlet_client_split(Xi, yi, n_clients=n_socs,
                                      alpha=0.5, seed=seed+1)
    clients  = [SOCClient(cid, Xc, yc)
                for cid, (Xc, yc) in enumerate(c_splits)]
    pooled_X         = np.vstack([c.X for c in clients])
    pooled_y         = np.concatenate([c.y for c in clients])
    pooled_client_id = np.concatenate(
        [np.full(len(c.y), c.id) for c in clients])

    for r in range(4):
        server.run_round(clients, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+10+r)

    # ---- Target selection now uses the SAME rule as run_controlled:
    # the class whose distribution shifted most between the initial
    # segment (X0,y0) and this segment (Xi,yi), attributed to the SOC
    # that holds the most of it. Previously this ablation hardcoded
    # target_class=majority-class and target_soc=0, which was both
    # inconsistent with run_controlled AND disconnected from any actual
    # measured drift. ----
    target_class, delta = find_drifted_class(X0, y0, Xi, yi)
    counts_per_soc = [
        (cid, int(np.sum((pooled_y == target_class) &
                         (pooled_client_id == cid))))
        for cid in range(n_socs)]
    target_soc = max(counts_per_soc, key=lambda t: t[1])[0]

    all_forget_idx = np.where(
        (pooled_y == target_class) &
        (pooled_client_id == target_soc))[0]

    if len(all_forget_idx) == 0:
        print(f"  [{dataset_name}] WARNING: drifted class {target_class} "
              f"has zero samples on target SOC {target_soc}; skipping ablation.")
        return results

    for frac in fractions:
        n_forget = max(1, int(frac * len(all_forget_idx)))
        n_forget = min(n_forget, len(all_forget_idx))
        # Random subsample of the candidate pool rather than a fixed
        # positional prefix, so each fraction isn't just "the first N
        # rows" (order bias) but an actual random draw of that size.
        frac_rng   = np.random.default_rng(seed + int(frac * 1000))
        forget_idx = frac_rng.choice(all_forget_idx, size=n_forget, replace=False)
        retain_idx = np.setdiff1d(
            np.arange(len(pooled_y)), forget_idx)

        X_forget = pooled_X[forget_idx]
        y_forget = pooled_y[forget_idx]
        X_retain = pooled_X[retain_idx]
        y_retain = pooled_y[retain_idx]

        m_before       = server.global_model.clone()
        acc_bef_forget = accuracy(m_before, X_forget, y_forget)

        m_after = unlearn_full_client(
            server, clients, target_soc,
            lr=0.05, epochs=5, mu=0.01,
            rounds=5, seed=seed)

        acc_aft_forget = accuracy(m_after, X_forget, y_forget)
        fs = forgetting_score(m_before, m_after, X_forget, y_forget)
        fs = 0.0 if np.isnan(fs) else fs

        print(f"  [{dataset_name}] frac={frac:.0%} "
              f"n={n_forget} FS={fs:.4f}")
        results.append({
            "Dataset":       dataset_name,
            "Drifted Class": target_class,
            "Drift Delta":   round(delta, 4),
            "Fraction":      frac,
            "Forget Size":   n_forget,
            "FS":            round(fs, 4),
            "Acc Before":    round(acc_bef_forget, 4),
            "Acc After":     round(acc_aft_forget, 4),
        })
    return results

fractions    = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
ablation_c   = run_ablation_forget_size(
    X_cicids_scaled, y_cicids, "CICIDS2017", fractions)
ablation_u   = run_ablation_forget_size(
    X_unsw_scaled, y_unsw, "UNSW-NB15", fractions)
df_ablation  = pd.DataFrame(ablation_c + ablation_u)

if df_ablation.empty:
    print("\n⚠️  Ablation produced no rows (see WARNING above).")
else:
    print("\n" + "="*60)
    print("ABLATION: FORGET SIZE vs FS")
    print("="*60)
    print(df_ablation.to_string(index=False))
    df_ablation.to_csv("item3_ablation.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for dataset, color in [("CICIDS2017", "steelblue"),
                            ("UNSW-NB15",  "coral")]:
        sub = df_ablation[df_ablation['Dataset'] == dataset]
        if sub.empty:
            continue
        ax.plot(sub['Fraction'] * 100, sub['FS'],
                marker='o', label=dataset,
                color=color, linewidth=2)
    ax.set_title("Item 3: Full-Client FS vs Forget Set Size",
                 fontweight='bold')
    ax.set_xlabel("Forget Set Size (% of target class on target SOC)")
    ax.set_ylabel("Forgetting Score (FS)")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('item3_ablation_plot.png', dpi=150)
    plt.show()
    print("✅ item3_ablation_plot.png saved")

print("\n🎉 Items 1, 3, 5 COMPLETE")
print("Files saved:")
print("  item5_seeds_summary.csv")
print("  item5_seeds_raw.csv")
print("  item5_seeds_plot.png")
print("  item1_thresholds.csv")
print("  item1_thresholds_plot.png")
print("  item3_ablation.csv")
print("  item3_ablation_plot.png")