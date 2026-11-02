"""
baseline_comparison.py
======================
Compares three approaches head-to-head:
  1. No Unlearning       — model left as-is (upper bound on MIA)
  2. Naive Full Client   — remove entire client, retrain all segments
  3. FDAM-UL (Ours)      — drift-segmented rollback + GA+EWC

This is the core paper contribution table.
Runs 5 seeds x 2 datasets x 3 methods.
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

print("Loading caches...")
X_c = np.load('cicids_X.npy');  y_c = np.load('cicids_y.npy')
d_c = np.load('cicids_days.npy')
X_u = np.load('unsw_X.npy');    y_u = np.load('unsw_y.npy')
d_u = np.load('unsw_files.npy')
print(f"CICIDS2017: {X_c.shape}   UNSW-NB15: {X_u.shape}")

SEEDS = (42, 123, 456, 789, 1024)


# ══════════════════════════════════════════════════════════
# SHARED: train model and find forget target
# ══════════════════════════════════════════════════════════
def find_forget_class(model, X_seg, y_seg, X_all, y_all,
                      min_acc=0.70, min_size=50):
    unique, counts = np.unique(y_seg, return_counts=True)
    candidates = []
    for cls, cnt in zip(unique, counts):
        if cnt < min_size:
            continue
        mask = y_seg == cls
        acc_cls = accuracy(model, X_seg[mask], y_seg[mask])
        if acc_cls < 0.50:
            continue
        concentration = cnt / max((y_all == cls).sum(), 1)
        candidates.append((cls, acc_cls,
                           acc_cls * concentration, int(cnt)))
    if not candidates:
        return None, 0.0
    candidates.sort(key=lambda x: x[2], reverse=True)
    return int(candidates[0][0]), float(candidates[0][1])


def train_full_model(X, y, seg_idx, n_socs, seed):
    """Train on all segments, save checkpoints at drift boundaries.
    Returns (server, seg_clients, checkpoints, segs)."""
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    server = FederatedServer(model_shape, seed=seed)
    adwin  = SimpleADWIN(delta_confidence=0.05,
                          min_window=2, max_window=400)
    segs   = np.unique(seg_idx)

    checkpoints = [{
        'seg_i':  -1,
        'params': server.global_model.get_flat_params().copy(),
    }]
    seg_clients = []
    prev_X = None

    for seg_i, seg_val in enumerate(segs):
        mask  = seg_idx == seg_val
        X_seg = X[mask].copy()
        y_seg = y[mask].copy()
        perm  = rng.permutation(len(y_seg))
        X_seg, y_seg = X_seg[perm], y_seg[perm]

        if prev_X is not None:
            pre_preds    = server.global_model.predict(X_seg)
            error_stream = (pre_preds != y_seg).astype(float)
            drift_flagged = False
            for err in error_stream:
                if adwin.update(float(err)):
                    drift_flagged = True
                    break
            if drift_flagged:
                delta, _, _ = measure_drift_magnitude(prev_X, X_seg)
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

    return server, seg_clients, checkpoints, segs


def get_forget_sets(server, seg_clients, checkpoints,
                    segs, X, y, rng):
    """Find target segment and forget/retain sets."""
    drift_ckpts = [c for c in checkpoints if c['seg_i'] >= 0]
    if not drift_ckpts:
        return None

    target_seg_i = drift_ckpts[-1]['seg_i']
    c_tgt    = seg_clients[target_seg_i]
    pooled_X = np.vstack([c.X for c in c_tgt])
    pooled_y = np.concatenate([c.y for c in c_tgt])

    tc, acc_b = find_forget_class(
        server.global_model, pooled_X, pooled_y,
        X, y, min_acc=0.70, min_size=50)

    if tc is None or acc_b < 0.50:
        return None

    mask_f = pooled_y == tc
    X_forget = pooled_X[mask_f]
    y_forget = pooled_y[mask_f]

    X_retain = np.vstack(
        [c.X[c.y != tc] for c in c_tgt
         if (c.y != tc).sum() > 0])
    y_retain = np.concatenate(
        [c.y[c.y != tc] for c in c_tgt
         if (c.y != tc).sum() > 0])

    if len(X_retain) < 10:
        return None

    acc_r_before = accuracy(server.global_model, X_retain, y_retain)
    if acc_r_before < 0.30:
        return None

    n_hold = min(len(X_forget), 60)
    hi     = rng.choice(len(X_retain), size=n_hold, replace=False)
    n_take = min(len(X_forget), n_hold)

    return {
        'target_seg_i': target_seg_i,
        'tc':           tc,
        'acc_b':        acc_b,
        'X_forget':     X_forget,
        'y_forget':     y_forget,
        'X_retain':     X_retain,
        'y_retain':     y_retain,
        'acc_r_before': acc_r_before,
        'X_hold':       X_retain[hi],
        'y_hold':       y_retain[hi],
        'n_take':       n_take,
        'c_tgt':        c_tgt,
    }


def compute_metrics(m_after, m_before, fset, seed):
    acc_f = accuracy(m_after, fset['X_forget'], fset['y_forget'])
    acc_r = accuracy(m_after, fset['X_retain'], fset['y_retain'])
    fs = max(0.0, (fset['acc_b'] - acc_f) / fset['acc_b']
             ) if fset['acc_b'] > 1e-9 else 0.0
    rs = max(0.0, acc_r / fset['acc_r_before']
             ) if fset['acc_r_before'] > 1e-9 else 1.0
    n  = fset['n_take']
    mia = membership_inference_attack(
        m_after,
        fset['X_forget'][:n], fset['y_forget'][:n],
        fset['X_hold'][:n],   fset['y_hold'][:n],
        seed=seed) if n >= 10 else 0.5
    eps = epsilon_forgetting_bound(m_after, m_before)
    return round(fs,4), round(rs,4), round(mia,4), round(eps,4)


# ══════════════════════════════════════════════════════════
# METHOD 1 — No Unlearning (baseline floor)
# ══════════════════════════════════════════════════════════
def method_no_unlearning(server, fset, seed):
    """Model left as-is. FS should be ~0, MIA should be high."""
    m_before = server.global_model.clone()
    # No changes — same model
    fs, rs, mia, eps = compute_metrics(
        server.global_model, m_before, fset, seed)
    return fs, rs, mia, eps


# ══════════════════════════════════════════════════════════
# METHOD 2 — Naive Full Client Removal
# ══════════════════════════════════════════════════════════
def method_naive_full_client(server, seg_clients, segs,
                              fset, model_shape, seed):
    """Remove target client entirely, retrain all segments."""
    target_seg_i = fset['target_seg_i']
    tc           = fset['tc']
    rng          = np.random.default_rng(seed)
    n_socs       = len(seg_clients[0])

    m_before   = server.global_model.clone()
    new_server = FederatedServer(model_shape, seed=seed)

    for seg_i in range(len(segs)):
        # Remove target client from target segment
        if seg_i == target_seg_i:
            retain_cl = [c for c in seg_clients[seg_i]
                         if c.id != 0]
            # Also remove forget class from remaining clients
            retain_cl2 = []
            for c in retain_cl:
                keep = c.y != tc
                if keep.sum() > 5:
                    retain_cl2.append(
                        SOCClient(c.id, c.X[keep], c.y[keep]))
            clients_to_use = retain_cl2
        else:
            clients_to_use = seg_clients[seg_i]

        if not clients_to_use:
            continue
        for r in range(4):
            new_server.run_round(
                clients_to_use, lr=0.08, epochs=3,
                mu=0.01, seed=seed+seg_i*10+r)

    fs, rs, mia, eps = compute_metrics(
        new_server.global_model, m_before, fset, seed)
    return fs, rs, mia, eps


# ══════════════════════════════════════════════════════════
# METHOD 3 — FDAM-UL: Drift-Segmented Checkpointing
# ══════════════════════════════════════════════════════════
def method_fdam_ul(server, seg_clients, checkpoints,
                   segs, fset, model_shape, seed):
    """Rollback to pre-drift checkpoint + GA+EWC + retrain."""
    target_seg_i = fset['target_seg_i']
    tc           = fset['tc']

    m_before = server.global_model.clone()

    # Find rollback checkpoint
    prev_ckpts    = [c for c in checkpoints
                     if c['seg_i'] < target_seg_i]
    rollback_ckpt = (prev_ckpts[-1] if prev_ckpts
                     else checkpoints[0])

    # Restore model to pre-drift state
    restore = FederatedServer(model_shape, seed=seed)
    restore.global_model.set_flat_params(
        rollback_ckpt['params'].copy())

    # GA+EWC unlearning
    restore.global_model = unlearn_gradient_ascent_ewc(
        restore.global_model,
        fset['X_forget'], fset['y_forget'],
        fset['X_retain'], fset['y_retain'],
        steps=20, lr=0.03, ewc_lambda=50.0, seed=seed)

    # Retrain target segment without forget class
    retain_cl = []
    for c in fset['c_tgt']:
        keep = c.y != tc
        if keep.sum() > 5:
            retain_cl.append(
                SOCClient(c.id, c.X[keep], c.y[keep]))
    if retain_cl:
        for r in range(5):
            restore.run_round(retain_cl, lr=0.08, epochs=3,
                              mu=0.01, seed=seed+r)

    # Continue on subsequent segments
    for post_i in range(target_seg_i + 1, len(segs)):
        for r in range(4):
            restore.run_round(
                seg_clients[post_i], lr=0.08, epochs=3,
                mu=0.01, seed=seed+post_i*10+r)

    fs, rs, mia, eps = compute_metrics(
        restore.global_model, m_before, fset, seed)
    return fs, rs, mia, eps


# ══════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("BASELINE COMPARISON — 3 methods x 2 datasets x 5 seeds")
print("="*60)

all_results = []

for ds_name, X, y, seg_idx in [
        ("CICIDS2017", X_c, y_c, d_c),
        ("UNSW-NB15",  X_u, y_u, d_u)]:

    print(f"\n{'='*60}")
    print(f"  {ds_name}")
    print(f"{'='*60}")
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        print(f"\n  Seed={seed} — training...", end=' ', flush=True)

        server, seg_clients, checkpoints, segs = train_full_model(
            X, y, seg_idx, n_socs=5, seed=seed)

        print(f"done ({len(checkpoints)} ckpts)")

        fset = get_forget_sets(
            server, seg_clients, checkpoints,
            segs, X, y, rng)

        if fset is None:
            print(f"  No valid forget set — skip")
            continue

        print(f"  Forget: class={fset['tc']} "
              f"n={len(fset['X_forget'])} "
              f"acc_before={fset['acc_b']:.3f}")

        # Method 1: No Unlearning
        fs1,rs1,mia1,eps1 = method_no_unlearning(
            server, fset, seed)
        print(f"  [No Unlearning]    "
              f"FS={fs1:.4f} RS={rs1:.4f} "
              f"MIA={mia1:.4f}")

        # Method 2: Naive Full Client
        fs2,rs2,mia2,eps2 = method_naive_full_client(
            server, seg_clients, segs,
            fset, model_shape, seed)
        print(f"  [Naive Full Client]"
              f" FS={fs2:.4f} RS={rs2:.4f} "
              f"MIA={mia2:.4f}")

        # Method 3: FDAM-UL
        fs3,rs3,mia3,eps3 = method_fdam_ul(
            server, seg_clients, checkpoints,
            segs, fset, model_shape, seed)
        print(f"  [FDAM-UL (Ours)]   "
              f"FS={fs3:.4f} RS={rs3:.4f} "
              f"MIA={mia3:.4f}")

        for method, fs, rs, mia, eps in [
            ("No Unlearning",    fs1, rs1, mia1, eps1),
            ("Naive Full Client",fs2, rs2, mia2, eps2),
            ("FDAM-UL (Ours)",   fs3, rs3, mia3, eps3),
        ]:
            all_results.append({
                'Dataset':  ds_name,
                'Method':   method,
                'Seed':     seed,
                'Forget n': len(fset['X_forget']),
                'FS':       fs,
                'RS':       rs,
                'MIA':      mia,
                'Epsilon':  eps,
            })

# ── Summary ──
df = pd.DataFrame(all_results)
print("\n" + "="*60)
print("SUMMARY — Mean +/- Std across 5 seeds")
print("="*60)

summary_rows = []
for ds in ['CICIDS2017', 'UNSW-NB15']:
    for method in ['No Unlearning',
                   'Naive Full Client',
                   'FDAM-UL (Ours)']:
        sub = df[(df['Dataset']==ds) & (df['Method']==method)]
        if sub.empty:
            continue
        row = {'Dataset': ds, 'Method': method}
        for m in ['FS', 'RS', 'MIA', 'Epsilon']:
            v = sub[m].values
            row[m] = f"{v.mean():.4f} +/- {v.std():.4f}"
        summary_rows.append(row)

df_sum = pd.DataFrame(summary_rows)
print(df_sum.to_string(index=False))

df.to_csv('baseline_comparison_raw.csv', index=False)
df_sum.to_csv('baseline_comparison_summary.csv', index=False)
print("\nSaved baseline_comparison_raw.csv")
print("Saved baseline_comparison_summary.csv")
print("\nDone")