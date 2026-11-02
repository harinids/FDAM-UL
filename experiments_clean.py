"""
experiments_clean.py — v3
Key fix: forget class selected by concentration in target segment
so it cannot be re-learned by other segments during retraining.
"""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, r'C:\Users\ASHRITHA\FDAM-UL')

from federated import SOCClient, FederatedServer
from drift import SimpleADWIN, measure_drift_magnitude
from verify import (accuracy, membership_inference_attack,
                    epsilon_forgetting_bound)
from unlearn import unlearn_gradient_ascent_ewc
from data import dirichlet_client_split

print("Loading rebuilt caches...")
X_c = np.load('cicids_X.npy')
y_c = np.load('cicids_y.npy')
d_c = np.load('cicids_days.npy')
X_u = np.load('unsw_X.npy')
y_u = np.load('unsw_y.npy')
d_u = np.load('unsw_files.npy')
print(f"CICIDS2017 : {X_c.shape}  segments={np.unique(d_c)}")
print(f"UNSW-NB15  : {X_u.shape}  segments={np.unique(d_u)}")


# ══════════════════════════════════════════════════════════
# HELPER — find forget class concentrated in target segment
# ══════════════════════════════════════════════════════════
def find_forget_class(model, X_seg, y_seg,
                      X_all, y_all,
                      min_acc=0.70, min_size=50):
    """
    Picks the forget class that is:
    1. Well-learned (acc >= min_acc)
    2. Has >= min_size samples in target segment
    3. Maximally concentrated in target segment
       (high fraction of global occurrences are here)
    Concentration prevents the class being re-learned
    from other segments during retraining.
    """
    unique, counts = np.unique(y_seg, return_counts=True)
    candidates = []
    for cls, cnt in zip(unique, counts):
        if cnt < min_size:
            continue
        mask = y_seg == cls
        acc_cls = accuracy(model, X_seg[mask], y_seg[mask])
        if acc_cls < 0.50:
            continue
        total_global = (y_all == cls).sum()
        concentration = cnt / max(total_global, 1)
        score = acc_cls * concentration
        candidates.append((cls, acc_cls, concentration,
                           score, int(cnt)))

    if not candidates:
        # Fallback: highest accuracy ignoring concentration
        for cls, cnt in zip(unique, counts):
            if cnt < min_size:
                continue
            mask = y_seg == cls
            acc_cls = accuracy(model, X_seg[mask], y_seg[mask])
            candidates.append((cls, acc_cls, 0.0,
                               acc_cls, int(cnt)))

    if not candidates:
        return None, 0.0

    candidates.sort(key=lambda x: x[3], reverse=True)
    best_cls, best_acc, conc, score, cnt = candidates[0]
    print(f"    Forget class={best_cls} acc={best_acc:.3f} "
          f"concentration_in_seg={conc:.3f} n={cnt}")
    return int(best_cls), float(best_acc)


# ══════════════════════════════════════════════════════════
# STEP A — NULL CALIBRATION
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP A — Null calibration (20 trials per dataset)")
print("="*60)


def run_null_calibration(X, y, seg_idx, n_trials=20, seed=0):
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    n_socs = 5
    segs = np.unique(seg_idx)

    # Train on first segment
    mask0 = seg_idx == segs[0]
    X0, y0 = X[mask0], y[mask0]
    server = FederatedServer(model_shape, seed=seed)
    cs = dirichlet_client_split(X0, y0, n_clients=n_socs,
                                alpha=0.5, seed=seed)
    cl = [SOCClient(cid, Xc, yc) for cid, (Xc, yc) in enumerate(cs)]
    for r in range(5):
        server.run_round(cl, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+r)

    # Train on second segment
    mask1 = seg_idx == segs[1]
    X1, y1 = X[mask1], y[mask1]
    cs1 = dirichlet_client_split(X1, y1, n_clients=n_socs,
                                  alpha=0.5, seed=seed+1)
    cl1 = [SOCClient(cid, Xc, yc) for cid, (Xc, yc) in enumerate(cs1)]
    for r in range(4):
        server.run_round(cl1, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+10+r)

    pooled_X = np.vstack([c.X for c in cl1])
    pooled_y = np.concatenate([c.y for c in cl1])

    tc, acc_b = find_forget_class(
        server.global_model, pooled_X, pooled_y,
        y, y,   # pass full y for concentration calc
        min_acc=0.60, min_size=20)

    if tc is None:
        print("  No valid class — using defaults")
        return {'fs_thresh': 0.10, 'rs_thresh': 0.80,
                'mia_thresh': 0.70}

    mask_f = pooled_y == tc
    mask_r = ~mask_f
    X_forget = pooled_X[mask_f][:80]
    y_forget = pooled_y[mask_f][:80]
    X_retain = pooled_X[mask_r]
    y_retain = pooled_y[mask_r]
    m_before = server.global_model.clone()

    fs_vals, rs_vals, mia_vals = [], [], []
    for trial in range(n_trials):
        rng2 = np.random.default_rng(trial * 137)
        p = m_before.get_flat_params().copy()
        noise = rng2.normal(0, 0.05, size=p.shape)
        null_m = m_before.clone()
        null_m.set_flat_params(p + noise)

        acc_fb = accuracy(m_before, X_forget, y_forget)
        acc_fa = accuracy(null_m,   X_forget, y_forget)
        acc_rb = accuracy(m_before, X_retain, y_retain)
        acc_ra = accuracy(null_m,   X_retain, y_retain)

        fs = max(0.0, (acc_fb - acc_fa) / acc_fb
                 ) if acc_fb > 1e-9 else 0.0
        rs = max(0.0, acc_ra / acc_rb
                 ) if acc_rb > 1e-9 else 1.0

        n_hold = min(len(X_forget), 40)
        hi = rng2.choice(len(X_retain), size=n_hold, replace=False)
        n_take = min(len(X_forget), n_hold)
        mia = membership_inference_attack(
            null_m,
            X_forget[:n_take], y_forget[:n_take],
            X_retain[hi[:n_take]], y_retain[hi[:n_take]],
            seed=trial) if n_take >= 10 else 0.5

        fs_vals.append(fs)
        rs_vals.append(rs)
        mia_vals.append(mia)

    fs_a = np.array(fs_vals)
    rs_a = np.array(rs_vals)
    mi_a = np.array(mia_vals)

    fs_thresh  = float(fs_a.mean()  + 2*fs_a.std())
    rs_thresh  = float(rs_a.mean()  - 2*rs_a.std())
    mia_thresh = float(mi_a.mean()  + 2*mi_a.std())

    # Clamp to sensible ranges
    fs_thresh  = max(0.05,  min(fs_thresh,  0.80))
    rs_thresh  = max(0.50,  min(rs_thresh,  0.99))
    mia_thresh = max(0.60,  min(mia_thresh, 1.00))

    print(f"  Null FS  = {fs_a.mean():.4f} +/- {fs_a.std():.4f} "
          f"-> threshold >= {fs_thresh:.4f}")
    print(f"  Null RS  = {rs_a.mean():.4f} +/- {rs_a.std():.4f} "
          f"-> threshold >= {rs_thresh:.4f}")
    print(f"  Null MIA = {mi_a.mean():.4f} +/- {mi_a.std():.4f} "
          f"-> threshold <= {mia_thresh:.4f}")

    return {'fs_thresh': fs_thresh,
            'rs_thresh': rs_thresh,
            'mia_thresh': mia_thresh}


print("\nCalibrating CICIDS2017...")
thresh_c = run_null_calibration(X_c, y_c, d_c, n_trials=20)
print("\nCalibrating UNSW-NB15...")
thresh_u = run_null_calibration(X_u, y_u, d_u, n_trials=20)


# ══════════════════════════════════════════════════════════
# STEP B — MAIN EXPERIMENT
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP B — Main experiment (3 seeds x 2 datasets)")
print("="*60)


def run_experiment(X, y, seg_idx, dataset_name,
                   thresholds, seeds=(42, 123, 456)):
    n_classes = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    n_socs = 5
    segs = np.unique(seg_idx)
    fs_t  = thresholds['fs_thresh']
    rs_t  = thresholds['rs_thresh']
    mia_t = thresholds['mia_thresh']

    print(f"\n{'='*60}")
    print(f"  {dataset_name}  |  segments={len(segs)}")
    print(f"  Thresholds: FS>={fs_t:.3f}  RS>={rs_t:.3f}  "
          f"MIA<={mia_t:.3f}")
    print(f"{'='*60}")

    all_results = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        server = FederatedServer(model_shape, seed=seed)
        adwin  = SimpleADWIN(delta_confidence=0.05,
                             min_window=2, max_window=400)

        checkpoints = [{
            'seg_i':  -1,
            'params': server.global_model.get_flat_params().copy(),
        }]
        seg_clients = []
        seg_data    = []
        prev_X      = None

        print(f"\n  Seed={seed} — Training:")

        for seg_i, seg_val in enumerate(segs):
            mask  = seg_idx == seg_val
            X_seg = X[mask].copy()
            y_seg = y[mask].copy()
            perm  = rng.permutation(len(y_seg))
            X_seg = X_seg[perm]
            y_seg = y_seg[perm]

            # Drift detection via per-sample error stream
            if prev_X is not None:
                pre_preds    = server.global_model.predict(X_seg)
                error_stream = (pre_preds != y_seg).astype(float)
                drift_flagged = False
                for err in error_stream:
                    if adwin.update(float(err)):
                        drift_flagged = True
                        break
                if drift_flagged:
                    delta, _, _ = measure_drift_magnitude(
                        prev_X, X_seg)
                    checkpoints.append({
                        'seg_i':  seg_i,
                        'params': server.global_model
                                       .get_flat_params().copy(),
                        'delta':  delta,
                    })
                    print(f"    [Seg {seg_i}] DRIFT delta={delta:.3f}"
                          f" -> ckpt saved (total={len(checkpoints)})")

            cs = dirichlet_client_split(
                X_seg, y_seg, n_clients=n_socs,
                alpha=0.5, seed=seed+seg_i)
            clients = [SOCClient(cid, Xc, yc)
                       for cid, (Xc, yc) in enumerate(cs)]
            for r in range(4):
                server.run_round(clients, lr=0.08, epochs=3,
                                 mu=0.01, seed=seed+seg_i*10+r)

            acc = accuracy(server.global_model, X_seg, y_seg)
            print(f"    [Seg {seg_i+1}] acc={acc:.3f} "
                  f"ckpts={len(checkpoints)}")
            seg_clients.append(clients)
            seg_data.append((X_seg, y_seg))
            prev_X = X_seg

        print(f"\n  Total checkpoints: {len(checkpoints)}")
        drift_ckpts = [c for c in checkpoints if c['seg_i'] >= 0]

        if not drift_ckpts:
            print("  No drift detected — skipping unlearning")
            continue

        # Target second drift segment (more diverse classes)
        target_seg_i = drift_ckpts[-1]['seg_i']
                        
        print(f"\n  Targeting segment {target_seg_i}")

        c_tgt    = seg_clients[target_seg_i]
        pooled_X = np.vstack([c.X for c in c_tgt])
        pooled_y = np.concatenate([c.y for c in c_tgt])

        # Find forget class — concentrated in this segment
        tc, acc_b = find_forget_class(
            server.global_model, pooled_X, pooled_y,
            X, y,   # full dataset for concentration calc
            min_acc=0.70, min_size=50)

        if tc is None or acc_b < 0.50:
            print(f"  No valid forget class (acc={acc_b:.3f}) — skip")
            continue

        mask_f   = pooled_y == tc
        X_forget = pooled_X[mask_f]
        y_forget = pooled_y[mask_f]

        # Retain = everything except forget class, all clients
        X_retain_all = np.vstack(
            [c.X[c.y != tc] for c in c_tgt
             if (c.y != tc).sum() > 0])
        y_retain_all = np.concatenate(
            [c.y[c.y != tc] for c in c_tgt
             if (c.y != tc).sum() > 0])

        print(f"  Forget n={len(X_forget)}  "
              f"acc_before={acc_b:.3f}")
        print(f"  Retain n={len(X_retain_all)}")

        if len(X_retain_all) < 10:
            print("  Retain too small — skip")
            continue

        # Holdout for MIA from retain set
        n_hold = min(len(X_forget), 60)
        hi     = rng.choice(len(X_retain_all),
                             size=n_hold, replace=False)
        X_hold = X_retain_all[hi]
        y_hold = y_retain_all[hi]
        n_take = min(len(X_forget), n_hold)

        m_before     = server.global_model.clone()
        acc_r_before = accuracy(m_before, X_retain_all, y_retain_all)
        # Skip if retain accuracy too low — RS will be meaningless
        if acc_r_before < 0.30:
            print(f"  acc_retain_before={acc_r_before:.3f} < 0.30 "
                  f"— retain set not yet learned, skip")
            continue

        # Roll back to checkpoint before target segment
        prev_ckpts    = [c for c in checkpoints
                         if c['seg_i'] < target_seg_i]
        rollback_ckpt = (prev_ckpts[-1] if prev_ckpts
                         else checkpoints[0])
        print(f"  Rolling back to ckpt seg={rollback_ckpt['seg_i']}")

        restore = FederatedServer(model_shape, seed=seed)
        restore.global_model.set_flat_params(
            rollback_ckpt['params'].copy())

        acc_rolled = accuracy(restore.global_model,
                              X_forget, y_forget)
        print(f"  After rollback: acc_forget={acc_rolled:.3f}")

        # GA+EWC unlearning on rolled-back model
        restore.global_model = unlearn_gradient_ascent_ewc(
            restore.global_model,
            X_forget, y_forget,
            X_retain_all, y_retain_all,
            steps=20, lr=0.03, ewc_lambda=50.0, seed=seed)

        # Retrain on retain clients (forget class excluded)
        retain_clients = []
        for c in c_tgt:
            keep = c.y != tc
            if keep.sum() > 5:
                retain_clients.append(
                    SOCClient(c.id, c.X[keep], c.y[keep]))

        if retain_clients:
            for r in range(5):
                restore.run_round(retain_clients, lr=0.08,
                                  epochs=3, mu=0.01,
                                  seed=seed+r)

        # Continue on subsequent segments
        for post_i in range(target_seg_i + 1, len(segs)):
            for r in range(4):
                restore.run_round(
                    seg_clients[post_i], lr=0.08,
                    epochs=3, mu=0.01,
                    seed=seed+post_i*10+r)

        m_after     = restore.global_model
        acc_f_after = accuracy(m_after, X_forget, y_forget)
        acc_r_after = accuracy(m_after, X_retain_all, y_retain_all)

        fs = max(0.0, (acc_b - acc_f_after) / acc_b
                 ) if acc_b > 1e-9 else 0.0
        rs = max(0.0, acc_r_after / acc_r_before
                 ) if acc_r_before > 1e-9 else 1.0

        mia = membership_inference_attack(
            m_after,
            X_forget[:n_take], y_forget[:n_take],
            X_hold[:n_take],   y_hold[:n_take],
            seed=seed) if n_take >= 10 else 0.5

        eps  = epsilon_forgetting_bound(m_after, m_before)
        cert = (fs >= fs_t and rs >= rs_t and mia <= mia_t)

        print(f"\n  RESULT [seed={seed}]:")
        print(f"  acc_forget : {acc_b:.3f} -> {acc_f_after:.3f}")
        print(f"  acc_retain : {acc_r_before:.3f} -> {acc_r_after:.3f}")
        print(f"  FS={fs:.4f}  RS={rs:.4f}  "
              f"MIA={mia:.4f}  eps={eps:.4f}")
        print(f"  Certified={cert}")

        all_results.append({
            'Dataset':      dataset_name,
            'Seed':         seed,
            'Seg Target':   target_seg_i,
            'Forget Cls':   tc,
            'Forget n':     len(X_forget),
            'Acc Before':   round(acc_b, 4),
            'Acc After':    round(acc_f_after, 4),
            'Rollback acc': round(acc_rolled, 4),
            'FS':           round(fs, 4),
            'RS':           round(rs, 4),
            'MIA':          round(mia, 4),
            'Epsilon':      round(eps, 4),
            'FS thresh':    round(fs_t, 4),
            'RS thresh':    round(rs_t, 4),
            'MIA thresh':   round(mia_t, 4),
            'Certified':    cert,
            'Checkpoints':  len(checkpoints),
        })

    return all_results


results_c = run_experiment(
    X_c, y_c, d_c, "CICIDS2017", thresh_c,
    seeds=(42, 123, 456, 789, 1024))

results_u = run_experiment(
    X_u, y_u, d_u, "UNSW-NB15", thresh_u,
    seeds=(42, 123, 456, 789, 1024))

df = pd.DataFrame(results_c + results_u)

print("\n" + "="*60)
print("FINAL RESULTS TABLE")
print("="*60)
if df.empty:
    print("No results — check warnings above")
else:
    cols = ['Dataset', 'Seed', 'Forget n', 'Acc Before',
            'Acc After', 'Rollback acc',
            'FS', 'RS', 'MIA', 'Epsilon', 'Certified']
    print(df[cols].to_string(index=False))
    df.to_csv('experiments_clean_results.csv', index=False)
    print("\nSaved experiments_clean_results.csv")

    print("\n-- Mean +/- Std per dataset --")
    for ds in ['CICIDS2017', 'UNSW-NB15']:
        sub = df[df['Dataset'] == ds]
        if sub.empty:
            continue
        print(f"\n{ds}:")
        for m in ['FS', 'RS', 'MIA', 'Epsilon']:
            v = sub[m].values
            print(f"  {m}: {v.mean():.4f} +/- {v.std():.4f}")
        print(f"  Cert rate: {sub['Certified'].mean()*100:.0f}%")
# ══════════════════════════════════════════════════════════
# QUESTION 1 — Node count sensitivity: 5 vs 7 clients
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("NODE SENSITIVITY: 5 vs 7 SOC clients")
print("="*60)

def run_node_sensitivity(X, y, seg_idx, dataset_name,
                         thresholds, node_counts=(5, 7),
                         seeds=(42, 123, 456)):
    segs        = np.unique(seg_idx)
    fs_t        = thresholds['fs_thresh']
    rs_t        = thresholds['rs_thresh']
    mia_t       = thresholds['mia_thresh']
    all_results = []

    for n_socs in node_counts:
        fs_vals, rs_vals, mia_vals, cert_vals = [], [], [], []
        print(f"\n  {dataset_name} | n_socs={n_socs}")

        for seed in seeds:
            rng         = np.random.default_rng(seed)
            n_classes   = len(np.unique(y))
            model_shape = (X.shape[1], 64, 32, n_classes)
            server      = FederatedServer(model_shape, seed=seed)
            adwin       = SimpleADWIN(delta_confidence=0.05,
                                      min_window=2, max_window=400)
            checkpoints = [{
                'seg_i':  -1,
                'params': server.global_model.get_flat_params().copy(),
            }]
            seg_clients = []
            prev_X      = None

            for seg_i, seg_val in enumerate(segs):
                mask  = seg_idx == seg_val
                X_seg = X[mask].copy()
                y_seg = y[mask].copy()
                perm  = rng.permutation(len(y_seg))
                X_seg = X_seg[perm]
                y_seg = y_seg[perm]

                if prev_X is not None:
                    pre_preds    = server.global_model.predict(X_seg)
                    error_stream = (pre_preds != y_seg).astype(float)
                    drift_flagged = False
                    for err in error_stream:
                        if adwin.update(float(err)):
                            drift_flagged = True
                            break
                    if drift_flagged:
                        delta, _, _ = measure_drift_magnitude(
                            prev_X, X_seg)
                        checkpoints.append({
                            'seg_i':  seg_i,
                            'params': server.global_model
                                           .get_flat_params().copy(),
                            'delta':  delta,
                        })

                cs = dirichlet_client_split(
                    X_seg, y_seg, n_clients=n_socs,
                    alpha=0.5, seed=seed+seg_i)
                clients = [SOCClient(cid, Xc, yc)
                           for cid, (Xc, yc) in enumerate(cs)]
                for r in range(4):
                    server.run_round(clients, lr=0.08, epochs=3,
                                     mu=0.01, seed=seed+seg_i*10+r)

                seg_clients.append(clients)
                prev_X = X_seg

            drift_ckpts = [c for c in checkpoints if c['seg_i'] >= 0]
            if not drift_ckpts:
                continue

            target_seg_i = drift_ckpts[-1]['seg_i']
            c_tgt    = seg_clients[target_seg_i]
            pooled_X = np.vstack([c.X for c in c_tgt])
            pooled_y = np.concatenate([c.y for c in c_tgt])

            tc, acc_b = find_forget_class(
                server.global_model, pooled_X, pooled_y,
                X, y, min_acc=0.70, min_size=50)

            if tc is None or acc_b < 0.50:
                continue

            mask_f = pooled_y == tc
            X_forget = pooled_X[mask_f]
            y_forget = pooled_y[mask_f]
            X_retain_all = np.vstack(
                [c.X[c.y != tc] for c in c_tgt
                 if (c.y != tc).sum() > 0])
            y_retain_all = np.concatenate(
                [c.y[c.y != tc] for c in c_tgt
                 if (c.y != tc).sum() > 0])

            if len(X_retain_all) < 10:
                continue

            n_hold = min(len(X_forget), 60)
            hi     = rng.choice(len(X_retain_all),
                                 size=n_hold, replace=False)
            n_take = min(len(X_forget), n_hold)

            m_before     = server.global_model.clone()
            acc_r_before = accuracy(m_before, X_retain_all, y_retain_all)
            if acc_r_before < 0.30:
                continue

            prev_ckpts    = [c for c in checkpoints
                             if c['seg_i'] < target_seg_i]
            rollback_ckpt = (prev_ckpts[-1] if prev_ckpts
                             else checkpoints[0])

            restore = FederatedServer(model_shape, seed=seed)
            restore.global_model.set_flat_params(
                rollback_ckpt['params'].copy())

            restore.global_model = unlearn_gradient_ascent_ewc(
                restore.global_model,
                X_forget, y_forget,
                X_retain_all, y_retain_all,
                steps=20, lr=0.03, ewc_lambda=50.0, seed=seed)

            retain_clients = [
                SOCClient(c.id, c.X[c.y != tc], c.y[c.y != tc])
                for c in c_tgt if (c.y != tc).sum() > 5]
            if retain_clients:
                for r in range(5):
                    restore.run_round(retain_clients, lr=0.08,
                                      epochs=3, mu=0.01, seed=seed+r)

            for post_i in range(target_seg_i + 1, len(segs)):
                for r in range(4):
                    restore.run_round(
                        seg_clients[post_i], lr=0.08,
                        epochs=3, mu=0.01,
                        seed=seed+post_i*10+r)

            m_after     = restore.global_model
            acc_f_after = accuracy(m_after, X_forget, y_forget)
            acc_r_after = accuracy(m_after, X_retain_all, y_retain_all)

            fs  = max(0.0, (acc_b - acc_f_after) / acc_b
                      ) if acc_b > 1e-9 else 0.0
            rs  = max(0.0, acc_r_after / acc_r_before
                      ) if acc_r_before > 1e-9 else 1.0
            mia = membership_inference_attack(
                m_after,
                X_forget[:n_take], y_forget[:n_take],
                X_retain_all[hi[:n_take]],
                y_retain_all[hi[:n_take]],
                seed=seed) if n_take >= 10 else 0.5

            cert = (fs >= fs_t and rs >= rs_t and mia <= mia_t)
            print(f"    seed={seed} FS={fs:.4f} RS={rs:.4f} "
                  f"MIA={mia:.4f} cert={cert}")

            fs_vals.append(fs)
            rs_vals.append(rs)
            mia_vals.append(mia)
            cert_vals.append(int(cert))

        if fs_vals:
            all_results.append({
                'Dataset':    dataset_name,
                'n_clients':  n_socs,
                'FS mean':    round(np.mean(fs_vals), 4),
                'FS std':     round(np.std(fs_vals),  4),
                'RS mean':    round(np.mean(rs_vals),  4),
                'RS std':     round(np.std(rs_vals),   4),
                'MIA mean':   round(np.mean(mia_vals), 4),
                'MIA std':    round(np.std(mia_vals),  4),
                'Cert rate':  f"{np.mean(cert_vals)*100:.0f}%",
            })

    return all_results


node_c = run_node_sensitivity(
    X_c, y_c, d_c, "CICIDS2017", thresh_c,
    node_counts=(5, 7), seeds=(42, 123, 456, 789, 1024))

node_u = run_node_sensitivity(
    X_u, y_u, d_u, "UNSW-NB15", thresh_u,
    node_counts=(5, 7), seeds=(42, 123, 456, 789, 1024))

df_node = pd.DataFrame(node_c + node_u)
print("\n" + "="*60)
print("NODE SENSITIVITY RESULTS")
print("="*60)
print(df_node.to_string(index=False))
df_node.to_csv("node_sensitivity_results.csv", index=False)
print("\nSaved node_sensitivity_results.csv")

# ══════════════════════════════════════════════════════════
# EWC ABLATION — lambda and steps sensitivity
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("EWC ABLATION — lambda and steps sensitivity")
print("="*60)

def run_ewc_ablation(X, y, seg_idx, dataset_name,
                     lambdas=(10, 30, 50, 100),
                     steps_list=(10, 15, 20, 25),
                     seed=42):
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    n_socs      = 5
    segs        = np.unique(seg_idx)
    rng         = np.random.default_rng(seed)

    # Train once, reuse for all ablation runs
    print(f"  [{dataset_name}] Training base model...")
    server      = FederatedServer(model_shape, seed=seed)
    adwin       = SimpleADWIN(delta_confidence=0.05,
                               min_window=2, max_window=400)
    checkpoints = [{'seg_i': -1,
                    'params': server.global_model
                                   .get_flat_params().copy()}]
    seg_clients = []
    prev_X      = None

    for seg_i, seg_val in enumerate(segs):
        mask  = seg_idx == seg_val
        X_seg = X[mask].copy()
        y_seg = y[mask].copy()
        perm  = rng.permutation(len(y_seg))
        X_seg, y_seg = X_seg[perm], y_seg[perm]

        if prev_X is not None:
            pre_preds    = server.global_model.predict(X_seg)
            error_stream = (pre_preds != y_seg).astype(float)
            df_flagged   = False
            for err in error_stream:
                if adwin.update(float(err)):
                    df_flagged = True
                    break
            if df_flagged:
                delta, _, _ = measure_drift_magnitude(prev_X, X_seg)
                checkpoints.append({
                    'seg_i':  seg_i,
                    'params': server.global_model
                                   .get_flat_params().copy(),
                    'delta':  delta})

        cs = dirichlet_client_split(
            X_seg, y_seg, n_clients=n_socs,
            alpha=0.5, seed=seed+seg_i)
        clients = [SOCClient(cid, Xc, yc)
                   for cid, (Xc, yc) in enumerate(cs)]
        for r in range(4):
            server.run_round(clients, lr=0.08, epochs=3,
                             mu=0.01, seed=seed+seg_i*10+r)
        seg_clients.append(clients)
        prev_X = X_seg

    # Get forget set
    drift_ckpts = [c for c in checkpoints if c['seg_i'] >= 0]
    if not drift_ckpts:
        print("  No drift detected")
        return []

    target_seg_i = drift_ckpts[-1]['seg_i']
    c_tgt    = seg_clients[target_seg_i]
    pooled_X = np.vstack([c.X for c in c_tgt])
    pooled_y = np.concatenate([c.y for c in c_tgt])

    tc, acc_b = find_forget_class(
        server.global_model, pooled_X, pooled_y,
        X, y, min_acc=0.70, min_size=50)

    if tc is None:
        print("  No valid forget class")
        return []

    mask_f       = pooled_y == tc
    X_forget     = pooled_X[mask_f]
    y_forget     = pooled_y[mask_f]
    X_retain_all = np.vstack(
        [c.X[c.y != tc] for c in c_tgt
         if (c.y != tc).sum() > 0])
    y_retain_all = np.concatenate(
        [c.y[c.y != tc] for c in c_tgt
         if (c.y != tc).sum() > 0])

    acc_r_before = accuracy(server.global_model,
                             X_retain_all, y_retain_all)
    n_hold  = min(len(X_forget), 60)
    hi      = rng.choice(len(X_retain_all),
                          size=n_hold, replace=False)
    n_take  = min(len(X_forget), n_hold)
    X_hold  = X_retain_all[hi]
    y_hold  = y_retain_all[hi]

    prev_ckpts    = [c for c in checkpoints
                     if c['seg_i'] < target_seg_i]
    rollback_ckpt = prev_ckpts[-1] if prev_ckpts else checkpoints[0]

    results = []

    # Lambda ablation (fixed steps=20)
    print(f"\n  Lambda ablation (steps=20 fixed):")
    for lam in lambdas:
        restore = FederatedServer(model_shape, seed=seed)
        restore.global_model.set_flat_params(
            rollback_ckpt['params'].copy())
        restore.global_model = unlearn_gradient_ascent_ewc(
            restore.global_model, X_forget, y_forget,
            X_retain_all, y_retain_all,
            steps=20, lr=0.03, ewc_lambda=float(lam), seed=seed)

        retain_cl = [SOCClient(c.id, c.X[c.y != tc], c.y[c.y != tc])
                     for c in c_tgt if (c.y != tc).sum() > 5]
        for r in range(5):
            restore.run_round(retain_cl, lr=0.08, epochs=3,
                              mu=0.01, seed=seed+r)
        for post_i in range(target_seg_i + 1, len(segs)):
            for r in range(4):
                restore.run_round(seg_clients[post_i], lr=0.08,
                                  epochs=3, mu=0.01,
                                  seed=seed+post_i*10+r)

        m = restore.global_model
        acc_f = accuracy(m, X_forget, y_forget)
        acc_r = accuracy(m, X_retain_all, y_retain_all)
        fs = max(0.0, (acc_b - acc_f) / acc_b
                 ) if acc_b > 1e-9 else 0.0
        rs = max(0.0, acc_r / acc_r_before
                 ) if acc_r_before > 1e-9 else 1.0
        mia = membership_inference_attack(
            m, X_forget[:n_take], y_forget[:n_take],
            X_hold[:n_take], y_hold[:n_take],
            seed=seed) if n_take >= 10 else 0.5
        print(f"    lambda={lam:4d}  FS={fs:.4f}  "
              f"RS={rs:.4f}  MIA={mia:.4f}")
        results.append({'Dataset': dataset_name,
                        'Ablation': 'lambda',
                        'Value': lam, 'Steps': 20,
                        'FS': round(fs,4), 'RS': round(rs,4),
                        'MIA': round(mia,4)})

    # Steps ablation (fixed lambda=50)
    print(f"\n  Steps ablation (lambda=50 fixed):")
    for steps in steps_list:
        restore = FederatedServer(model_shape, seed=seed)
        restore.global_model.set_flat_params(
            rollback_ckpt['params'].copy())
        restore.global_model = unlearn_gradient_ascent_ewc(
            restore.global_model, X_forget, y_forget,
            X_retain_all, y_retain_all,
            steps=steps, lr=0.03, ewc_lambda=50.0, seed=seed)

        retain_cl = [SOCClient(c.id, c.X[c.y != tc], c.y[c.y != tc])
                     for c in c_tgt if (c.y != tc).sum() > 5]
        for r in range(5):
            restore.run_round(retain_cl, lr=0.08, epochs=3,
                              mu=0.01, seed=seed+r)
        for post_i in range(target_seg_i + 1, len(segs)):
            for r in range(4):
                restore.run_round(seg_clients[post_i], lr=0.08,
                                  epochs=3, mu=0.01,
                                  seed=seed+post_i*10+r)

        m = restore.global_model
        acc_f = accuracy(m, X_forget, y_forget)
        acc_r = accuracy(m, X_retain_all, y_retain_all)
        fs = max(0.0, (acc_b - acc_f) / acc_b
                 ) if acc_b > 1e-9 else 0.0
        rs = max(0.0, acc_r / acc_r_before
                 ) if acc_r_before > 1e-9 else 1.0
        mia = membership_inference_attack(
            m, X_forget[:n_take], y_forget[:n_take],
            X_hold[:n_take], y_hold[:n_take],
            seed=seed) if n_take >= 10 else 0.5
        print(f"    steps={steps:3d}  FS={fs:.4f}  "
              f"RS={rs:.4f}  MIA={mia:.4f}")
        results.append({'Dataset': dataset_name,
                        'Ablation': 'steps',
                        'Value': steps, 'Lambda': 50,
                        'FS': round(fs,4), 'RS': round(rs,4),
                        'MIA': round(mia,4)})
    return results

abl_c = run_ewc_ablation(X_c, y_c, d_c, "CICIDS2017")
abl_u = run_ewc_ablation(X_u, y_u, d_u, "UNSW-NB15")
df_abl = pd.DataFrame(abl_c + abl_u)
print("\n" + "="*60)
print("EWC ABLATION RESULTS")
print("="*60)
print(df_abl.to_string(index=False))
df_abl.to_csv("ewc_ablation_results.csv", index=False)
print("\nSaved ewc_ablation_results.csv")

print("\nDone")