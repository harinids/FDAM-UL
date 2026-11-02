"""
ewc_ablation.py
===============
Ablation study for EWC hyperparameters:
  - Lambda sensitivity: {10, 30, 50, 100}  (steps=20 fixed)
  - Steps sensitivity:  {10, 15, 20, 25}   (lambda=50 fixed)
Runs on both datasets, seed=42.
Validates the Q2 parameter choices (why lambda=50, why steps=20).
"""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, r'C:\Users\ASHRITHA\FDAM-UL')

from federated import SOCClient, FederatedServer
from drift import SimpleADWIN, measure_drift_magnitude
from verify import accuracy, membership_inference_attack
from unlearn import unlearn_gradient_ascent_ewc
from data import dirichlet_client_split

print("Loading caches...")
X_c = np.load('cicids_X.npy');  y_c = np.load('cicids_y.npy')
d_c = np.load('cicids_days.npy')
X_u = np.load('unsw_X.npy');    y_u = np.load('unsw_y.npy')
d_u = np.load('unsw_files.npy')
print(f"CICIDS2017: {X_c.shape}   UNSW-NB15: {X_u.shape}")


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


def train_and_get_forget_set(X, y, seg_idx, seed=42, n_socs=5):
    """Train full model and return everything needed for ablation."""
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    server = FederatedServer(model_shape, seed=seed)
    adwin  = SimpleADWIN(delta_confidence=0.05,
                          min_window=2, max_window=400)
    segs   = np.unique(seg_idx)

    checkpoints = [{'seg_i': -1,
                    'params': server.global_model
                                   .get_flat_params().copy()}]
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
                    'seg_i': seg_i,
                    'params': server.global_model
                                   .get_flat_params().copy(),
                    'delta': delta})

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
        return None

    target_seg_i = drift_ckpts[-1]['seg_i']
    c_tgt    = seg_clients[target_seg_i]
    pooled_X = np.vstack([c.X for c in c_tgt])
    pooled_y = np.concatenate([c.y for c in c_tgt])

    tc, acc_b = find_forget_class(
        server.global_model, pooled_X, pooled_y,
        X, y, min_acc=0.70, min_size=50)
    if tc is None:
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
    n_hold = min(len(X_forget), 60)
    rng2   = np.random.default_rng(seed + 999)
    hi     = rng2.choice(len(X_retain), size=n_hold, replace=False)
    n_take = min(len(X_forget), n_hold)

    prev_ckpts    = [c for c in checkpoints
                     if c['seg_i'] < target_seg_i]
    rollback_ckpt = prev_ckpts[-1] if prev_ckpts else checkpoints[0]

    retain_cl = [
        SOCClient(c.id, c.X[c.y != tc], c.y[c.y != tc])
        for c in c_tgt if (c.y != tc).sum() > 5]

    return {
        'model':          server.global_model,
        'model_shape':    model_shape,
        'rollback_ckpt':  rollback_ckpt,
        'X_forget':       X_forget,
        'y_forget':       y_forget,
        'X_retain':       X_retain,
        'y_retain':       y_retain,
        'acc_b':          acc_b,
        'acc_r_before':   acc_r_before,
        'X_hold':         X_retain[hi],
        'y_hold':         y_retain[hi],
        'n_take':         n_take,
        'retain_cl':      retain_cl,
        'seg_clients':    seg_clients,
        'target_seg_i':   target_seg_i,
        'segs':           segs,
        'tc':             tc,
        'seed':           seed,
    }


def run_one(fset, steps, lam):
    """Run one unlearning with given steps and lambda."""
    s    = fset
    seed = s['seed']

    restore = FederatedServer(s['model_shape'], seed=seed)
    restore.global_model.set_flat_params(
        s['rollback_ckpt']['params'].copy())

    restore.global_model = unlearn_gradient_ascent_ewc(
        restore.global_model,
        s['X_forget'], s['y_forget'],
        s['X_retain'], s['y_retain'],
        steps=steps, lr=0.03,
        ewc_lambda=float(lam), seed=seed)

    for r in range(5):
        restore.run_round(s['retain_cl'], lr=0.08,
                          epochs=3, mu=0.01, seed=seed+r)

    for post_i in range(s['target_seg_i'] + 1,
                        len(s['segs'])):
        for r in range(4):
            restore.run_round(
                s['seg_clients'][post_i], lr=0.08,
                epochs=3, mu=0.01,
                seed=seed+post_i*10+r)

    m = restore.global_model
    acc_f = accuracy(m, s['X_forget'], s['y_forget'])
    acc_r = accuracy(m, s['X_retain'], s['y_retain'])
    fs  = max(0.0, (s['acc_b'] - acc_f) / s['acc_b']
              ) if s['acc_b'] > 1e-9 else 0.0
    rs  = max(0.0, acc_r / s['acc_r_before']
              ) if s['acc_r_before'] > 1e-9 else 1.0
    n   = s['n_take']
    mia = membership_inference_attack(
        m,
        s['X_forget'][:n], s['y_forget'][:n],
        s['X_hold'][:n],   s['y_hold'][:n],
        seed=seed) if n >= 10 else 0.5

    return round(fs, 4), round(rs, 4), round(mia, 4)


# ── Main ──
print("\n" + "="*60)
print("EWC ABLATION STUDY")
print("="*60)

LAMBDAS    = [10, 30, 50, 100]
STEPS_LIST = [10, 15, 20, 25]
all_results = []

for ds_name, X, y, seg_idx in [
        ("CICIDS2017", X_c, y_c, d_c),
        ("UNSW-NB15",  X_u, y_u, d_u)]:

    print(f"\n{'='*60}")
    print(f"  {ds_name} — training base model (seed=42)...")
    fset = train_and_get_forget_set(X, y, seg_idx, seed=42)

    if fset is None:
        print("  Failed to get forget set — skip")
        continue

    print(f"  Forget class={fset['tc']}  "
          f"n={len(fset['X_forget'])}  "
          f"acc_before={fset['acc_b']:.3f}")

    # Lambda ablation (steps=20 fixed)
    print(f"\n  Lambda ablation (steps=20 fixed):")
    print(f"  {'Lambda':>8}  {'FS':>8}  {'RS':>8}  {'MIA':>8}")
    for lam in LAMBDAS:
        fs, rs, mia = run_one(fset, steps=20, lam=lam)
        marker = " <-- default" if lam == 50 else ""
        print(f"  {lam:>8}  {fs:>8.4f}  {rs:>8.4f}  "
              f"{mia:>8.4f}{marker}")
        all_results.append({
            'Dataset':   ds_name,
            'Ablation':  'lambda',
            'Lambda':    lam,
            'Steps':     20,
            'FS':        fs,
            'RS':        rs,
            'MIA':       mia,
        })

    # Steps ablation (lambda=50 fixed)
    print(f"\n  Steps ablation (lambda=50 fixed):")
    print(f"  {'Steps':>8}  {'FS':>8}  {'RS':>8}  {'MIA':>8}")
    for steps in STEPS_LIST:
        fs, rs, mia = run_one(fset, steps=steps, lam=50)
        marker = " <-- default" if steps == 20 else ""
        print(f"  {steps:>8}  {fs:>8.4f}  {rs:>8.4f}  "
              f"{mia:>8.4f}{marker}")
        all_results.append({
            'Dataset':   ds_name,
            'Ablation':  'steps',
            'Lambda':    50,
            'Steps':     steps,
            'FS':        fs,
            'RS':        rs,
            'MIA':       mia,
        })

df = pd.DataFrame(all_results)
print("\n" + "="*60)
print("FULL ABLATION TABLE")
print("="*60)
print(df.to_string(index=False))
df.to_csv("ewc_ablation_results.csv", index=False)
print("\nSaved ewc_ablation_results.csv")
print("\nDone")