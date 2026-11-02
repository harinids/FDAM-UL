"""
run_pipeline.py
----------------
End-to-end FDAM-UL run on the CICIDS2017 day-structure scenario:

  Data Preparation
        |
  Federated Learning Layer (SOC1..SOCn, FedProx)  <-- one round per "day"
        |
  Drift Detection Layer (ADWIN detects WHEN, KS-test measures delta)
        |
  Forget Set Construction (Adaptive Forget Policy -> low/medium/high tier)
        |
  Machine Unlearning Engine (influence fn / grad-ascent+EWC / full client)
        |
  Global Model Update (re-aggregate)
        |
  Verification & Certification (FS, RS, MIA, eps-bound -> Forgetting Cert.)

Run: py run_pipeline.py
"""
import json
import time
import numpy as np

from data import (generate_synthetic_cicids2017_like, load_real_cicids2017,
                   dirichlet_client_split, DAY_ATTACKS, ALL_CLASSES)
from federated import SOCClient, FederatedServer
from drift import SimpleADWIN, measure_drift_magnitude
from forget import AdaptiveForgetPolicy, construct_forget_set
from unlearn import unlearn_exact_influence, unlearn_gradient_ascent_ewc, unlearn_full_client
from verify import (accuracy, forgetting_score, retention_score,
                     membership_inference_attack, epsilon_forgetting_bound,
                     stability_plasticity_controller)

# ---- toggle between synthetic (default, no download needed) and real data ----
USE_REAL_DATA = False
REAL_CSV_DIR = "data/cicids2017_csv/"
MAX_ROWS_PER_DAY = 8_000  # tuned for ~8GB RAM machines; raise once this runs cleanly

N_SOCS = 5
SEED = 7


def log(msg):
    print(f"[FDAM-UL] {msg}")


def main():
    rng = np.random.default_rng(SEED)

    if USE_REAL_DATA:
        log(f"Loading REAL CICIDS2017 from {REAL_CSV_DIR} ...")
        day_data = load_real_cicids2017(REAL_CSV_DIR, max_rows_per_day=MAX_ROWS_PER_DAY)
        if not day_data:
            raise RuntimeError(
                f"No usable day data loaded from {REAL_CSV_DIR}. "
                "Check that the CSV filenames contain Monday/Tuesday/.../Friday "
                "and that a 'Label' column is present.")
    else:
        day_data = generate_synthetic_cicids2017_like(samples_per_class_per_day=300, seed=SEED)

    days = [d for d in DAY_ATTACKS if d in day_data]  # preserve Mon..Fri order, skip missing days
    n_features = day_data[days[0]][0].shape[1]  # infer input dim from whichever data source was used
    model_shape = (n_features, 64, 32, len(ALL_CLASSES))
    log(f"Using {'REAL' if USE_REAL_DATA else 'SYNTHETIC'} data: "
        f"{len(days)} days, {n_features} input features, {len(ALL_CLASSES)} classes")

    server = FederatedServer(model_shape, seed=SEED)
    adwin = SimpleADWIN(delta_confidence=0.05, min_window=2)
    forget_policy = AdaptiveForgetPolicy()
    ROUNDS_PER_DAY = 4  # multiple communication rounds per day -> gives ADWIN a real stream

    prev_day_X = None
    running_report = []

    # Hold out a fixed "never-seen" pool per day for MIA non-members
    holdout_pool_X, holdout_pool_y = [], []

    for day_i, day in enumerate(days):
        X_day, y_day = day_data[day]
        log(f"=== {day} === samples={len(y_day)} classes_present={DAY_ATTACKS[day]}")

        # carve off a small holdout slice (non-members for MIA) before splitting to clients
        n_hold = max(20, int(0.05 * len(y_day)))
        hold_idx = rng.choice(len(y_day), size=n_hold, replace=False)
        mask = np.ones(len(y_day), dtype=bool)
        mask[hold_idx] = False
        holdout_pool_X.append(X_day[hold_idx])
        holdout_pool_y.append(y_day[hold_idx])
        X_train_day, y_train_day = X_day[mask], y_day[mask]

        # split this day's traffic across SOCs (non-IID)
        client_splits = dirichlet_client_split(X_train_day, y_train_day, n_clients=N_SOCS, alpha=0.6, seed=SEED + day_i)
        clients = [SOCClient(cid, X, y) for cid, (X, y) in enumerate(client_splits)]
        # keep pooled (X, y, client_id) for forget-set construction later
        pooled_X = np.vstack([c.X for c in clients])
        pooled_y = np.concatenate([c.y for c in clients])
        pooled_client_id = np.concatenate([np.full(len(c.y), c.id) for c in clients])

        # ---- Drift Detection Layer (BEFORE adaptation): ADWIN watches the
        # CURRENT (previous day's) global model score each incoming sample of
        # today's traffic, one flow at a time -- this is what a deployed IDS
        # actually does, and it gives ADWIN a real per-sample stream (hundreds
        # of points/day) instead of just a handful of round-level summaries. ----
        pre_update_preds = server.global_model.predict(X_train_day)
        misclassified_stream = (pre_update_preds != y_train_day).astype(float)  # in [0,1]
        drift_flagged = False
        t_adwin = time.time()
        # Feed ADWIN per-batch mean error rate rather than one call per
        # individual sample -- see experiments.py's detect_drift() for the
        # full rationale. Combined with SimpleADWIN's own window cap +
        # vectorized cut-point scan, this avoids the O(n^2)-ish blowup the
        # original per-sample loop had on larger days.
        ADWIN_BATCH_SIZE = 32
        for start in range(0, len(misclassified_stream), ADWIN_BATCH_SIZE):
            batch_err_rate = float(misclassified_stream[start:start + ADWIN_BATCH_SIZE].mean())
            if adwin.update(batch_err_rate):
                drift_flagged = True
        log(f"  ...{day} ADWIN pass over {len(misclassified_stream)} samples "
            f"({(len(misclassified_stream)+ADWIN_BATCH_SIZE-1)//ADWIN_BATCH_SIZE} batches) done "
            f"({time.time()-t_adwin:.1f}s)")
        pre_update_acc = 1.0 - misclassified_stream.mean()

        # ---- Federated Learning Layer: FedProx comm. rounds adapt to today's data ----
        for r in range(ROUNDS_PER_DAY):
            t_round = time.time()
            server.run_round(clients, lr=0.08, epochs=3, mu=0.01, seed=SEED + day_i * 10 + r)
            log(f"  ...{day} FedProx round {r+1}/{ROUNDS_PER_DAY} done "
                f"({time.time()-t_round:.1f}s)")

        acc_on_day = accuracy(server.global_model, X_train_day, y_train_day)
        log(f"  pre-update accuracy on {day} (drift signal)={pre_update_acc:.3f} | "
            f"post-adaptation accuracy={acc_on_day:.3f} | ADWIN drift_flagged={drift_flagged}")

        day_report = {"day": day, "pre_update_accuracy": pre_update_acc,
                       "post_adaptation_accuracy": acc_on_day,
                       "adwin_drift_flagged": bool(drift_flagged)}

        if prev_day_X is not None and drift_flagged:
            delta, per_feat_stats, _ = measure_drift_magnitude(prev_day_X, X_train_day)
            severity = forget_policy.update_and_classify(delta)
            log(f"  DRIFT DETECTED. KS delta={delta:.3f} -> severity={severity}")

            # which class newly appeared today? -> the drift target
            new_classes = [c for c in DAY_ATTACKS[day] if c not in DAY_ATTACKS[days[day_i - 1]]]
            if new_classes:
                from data import CLASS_TO_IDX
                drifted_class_idx = CLASS_TO_IDX[new_classes[0]]
                # attribute drift to the SOC with the most samples of that class
                counts = [(cid, np.sum((pooled_y == drifted_class_idx) & (pooled_client_id == cid)))
                          for cid in range(N_SOCS)]
                drifted_client_id = max(counts, key=lambda t: t[1])[0]

                forget_idx, retain_idx = construct_forget_set(
                    severity, drifted_class_idx, drifted_client_id,
                    pooled_X, pooled_y, pooled_client_id)
                X_forget, y_forget = pooled_X[forget_idx], pooled_y[forget_idx]
                X_retain, y_retain = pooled_X[retain_idx], pooled_y[retain_idx]
                log(f"  forget set size={len(forget_idx)} (class={new_classes[0]}, SOC{drifted_client_id})")

                model_before = server.global_model.clone()

                # ---- Machine Unlearning Engine (severity-routed) ----
                if severity == "low" and len(X_forget) > 0:
                    server.global_model = unlearn_exact_influence(server.global_model, X_forget, y_forget)
                    method_used = "influence_functions"
                elif severity == "medium" and len(X_forget) > 0:
                    server.global_model = unlearn_gradient_ascent_ewc(
                        server.global_model, X_forget, y_forget, X_retain, y_retain,
                        steps=10, lr=0.02, ewc_lambda=30.0, seed=SEED + day_i)
                    method_used = "gradient_ascent_ewc"
                elif severity == "high":
                    server.global_model = unlearn_full_client(
                        server, clients, drifted_client_id, lr=0.05, epochs=3, mu=0.01,
                        rounds=3, seed=SEED + day_i)
                    method_used = "full_client_unlearning"
                else:
                    method_used = "none"

                # ---- Verification & Certification ----
                if len(X_forget) > 0 and len(X_retain) > 0:
                    hold_X = np.vstack(holdout_pool_X[:-1]) if len(holdout_pool_X) > 1 else holdout_pool_X[0]
                    hold_y = np.concatenate(holdout_pool_y[:-1]) if len(holdout_pool_y) > 1 else holdout_pool_y[0]
                    n_take = min(len(X_forget), len(hold_y))
                    fs = forgetting_score(model_before, server.global_model, X_forget, y_forget)
                    rs = retention_score(model_before, server.global_model, X_retain, y_retain)
                    # Random subsample rather than a positional truncation --
                    # X_forget/hold_X are not shuffled, so [:n_take] would
                    # silently bias which forget-set/holdout members the MIA
                    # attacker sees.
                    mia_rng = np.random.default_rng(SEED + day_i)
                    forget_take = mia_rng.choice(len(X_forget), size=n_take, replace=False)
                    hold_take = mia_rng.choice(len(hold_y), size=n_take, replace=False)
                    mia_auc = membership_inference_attack(
                        server.global_model, X_forget[forget_take], y_forget[forget_take],
                        hold_X[hold_take], hold_y[hold_take], seed=SEED + day_i)
                    eps_bound = epsilon_forgetting_bound(server.global_model, model_before)
                    cert = stability_plasticity_controller(fs, rs, mia_auc, eps_bound)

                    day_report.update({
                        "drift_delta": delta, "severity": severity,
                        "drifted_class": new_classes[0], "drifted_soc": int(drifted_client_id),
                        "unlearning_method": method_used,
                        "forget_set_size": int(len(forget_idx)),
                        "certificate": cert,
                    })
                    log(f"  FS={fs:.3f} RS={rs:.3f} MIA_AUC={mia_auc:.3f} "
                        f"eps_bound={eps_bound:.3f} certified={cert['certified']}")

        running_report.append(day_report)
        prev_day_X = X_train_day

    with open("fdam_ul_report.json", "w") as f:
        json.dump(running_report, f, indent=2)
    log("Saved report -> fdam_ul_report.json")
    return running_report


if __name__ == "__main__":
    main()