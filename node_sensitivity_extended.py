"""
node_sensitivity_extended.py
============================
Tests FDAM-UL with n_socs = 3, 4, 5, 6, 7, 8 clients.
3 seeds each. Plots FS, RS, MIA vs number of clients.
Guide question: is FS stable as we increase SOC count?
"""
import sys, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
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

SEEDS      = (42, 123, 456)
SOC_COUNTS = (3, 4, 5, 6, 7, 8)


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


def run_one_experiment(X, y, seg_idx, n_socs, seed):
    """
    Full pipeline: train + detect drift + checkpoint + unlearn.
    Returns dict of metrics or None if no valid forget set found.
    """
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    segs        = np.unique(seg_idx)
    server      = FederatedServer(model_shape, seed=seed)
    adwin       = SimpleADWIN(delta_confidence=0.05,
                               min_window=2, max_window=400)

    checkpoints = [{'seg_i': -1,
                    'params': server.global_model
                                   .get_flat_params().copy()}]
    seg_clients = []
    prev_X      = None

    # Train across all segments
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

    # Get target segment and forget set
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
    if acc_r_before < 0.20:
        return None

    n_hold = min(len(X_forget), 60)
    hi     = np.random.default_rng(seed+99).choice(
        len(X_retain), size=n_hold, replace=False)
    n_take = min(len(X_forget), n_hold)

    m_before = server.global_model.clone()

    # Rollback + GA+EWC
    prev_ckpts    = [c for c in checkpoints
                     if c['seg_i'] < target_seg_i]
    rollback_ckpt = prev_ckpts[-1] if prev_ckpts else checkpoints[0]

    restore = FederatedServer(model_shape, seed=seed)
    restore.global_model.set_flat_params(
        rollback_ckpt['params'].copy())

    restore.global_model = unlearn_gradient_ascent_ewc(
        restore.global_model, X_forget, y_forget,
        X_retain, y_retain,
        steps=20, lr=0.03, ewc_lambda=50.0, seed=seed)

    retain_cl = [
        SOCClient(c.id, c.X[c.y != tc], c.y[c.y != tc])
        for c in c_tgt if (c.y != tc).sum() > 5]
    if retain_cl:
        for r in range(5):
            restore.run_round(retain_cl, lr=0.08,
                              epochs=3, mu=0.01, seed=seed+r)

    for post_i in range(target_seg_i + 1, len(segs)):
        for r in range(4):
            restore.run_round(seg_clients[post_i], lr=0.08,
                              epochs=3, mu=0.01,
                              seed=seed+post_i*10+r)

    m_after     = restore.global_model
    acc_f_after = accuracy(m_after, X_forget, y_forget)
    acc_r_after = accuracy(m_after, X_retain, y_retain)

    fs = max(0.0, (acc_b - acc_f_after) / acc_b
             ) if acc_b > 1e-9 else 0.0
    rs = max(0.0, acc_r_after / acc_r_before
             ) if acc_r_before > 1e-9 else 1.0
    mia = membership_inference_attack(
        m_after,
        X_forget[:n_take], y_forget[:n_take],
        X_retain[hi[:n_take]], y_retain[hi[:n_take]],
        seed=seed) if n_take >= 10 else 0.5

    return {
        'fs':  round(fs, 4),
        'rs':  round(rs, 4),
        'mia': round(mia, 4),
        'forget_n':   len(X_forget),
        'acc_before': round(acc_b, 4),
        'acc_after':  round(acc_f_after, 4),
        'n_ckpts':    len(checkpoints),
    }


# ── MAIN LOOP ──
print("\n" + "="*60)
print("NODE SENSITIVITY: 3 to 8 SOC clients")
print("="*60)

all_results = []

for ds_name, X, y, seg_idx in [
        ("CICIDS2017", X_c, y_c, d_c),
        ("UNSW-NB15",  X_u, y_u, d_u)]:

    print(f"\n{'='*60}")
    print(f"  {ds_name}")
    print(f"{'='*60}")

    for n_socs in SOC_COUNTS:
        fs_vals, rs_vals, mia_vals = [], [], []

        for seed in SEEDS:
            print(f"  n_socs={n_socs}  seed={seed}  ...",
                  end=' ', flush=True)
            result = run_one_experiment(
                X, y, seg_idx, n_socs=n_socs, seed=seed)

            if result is None:
                print("skip (no valid forget set)")
                continue

            print(f"FS={result['fs']:.4f}  "
                  f"RS={result['rs']:.4f}  "
                  f"MIA={result['mia']:.4f}")

            fs_vals.append(result['fs'])
            rs_vals.append(result['rs'])
            mia_vals.append(result['mia'])

            all_results.append({
                'Dataset':   ds_name,
                'n_clients': n_socs,
                'Seed':      seed,
                'FS':        result['fs'],
                'RS':        result['rs'],
                'MIA':       result['mia'],
                'Forget n':  result['forget_n'],
                'Acc Before':result['acc_before'],
                'Acc After': result['acc_after'],
            })

        if fs_vals:
            print(f"\n  --> n_socs={n_socs} SUMMARY:")
            print(f"      FS  = {np.mean(fs_vals):.4f} "
                  f"+/- {np.std(fs_vals):.4f}")
            print(f"      RS  = {np.mean(rs_vals):.4f} "
                  f"+/- {np.std(rs_vals):.4f}")
            print(f"      MIA = {np.mean(mia_vals):.4f} "
                  f"+/- {np.std(mia_vals):.4f}")

# ── SAVE CSV ──
df = pd.DataFrame(all_results)
df.to_csv('node_sensitivity_3to8.csv', index=False)
print("\nSaved node_sensitivity_3to8.csv")

# ── SUMMARY TABLE ──
print("\n" + "="*60)
print("SUMMARY — Mean across seeds per n_clients")
print("="*60)

summary = []
for ds in ['CICIDS2017', 'UNSW-NB15']:
    for n in SOC_COUNTS:
        sub = df[(df['Dataset']==ds) & (df['n_clients']==n)]
        if sub.empty:
            continue
        summary.append({
            'Dataset':   ds,
            'n_clients': n,
            'FS_mean':   round(sub['FS'].mean(), 4),
            'FS_std':    round(sub['FS'].std(),  4),
            'RS_mean':   round(sub['RS'].mean(), 4),
            'RS_std':    round(sub['RS'].std(),  4),
            'MIA_mean':  round(sub['MIA'].mean(),4),
            'MIA_std':   round(sub['MIA'].std(), 4),
        })

df_sum = pd.DataFrame(summary)
print(df_sum.to_string(index=False))
df_sum.to_csv('node_sensitivity_3to8_summary.csv', index=False)

# ── PLOT ──
print("\nGenerating graphs...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('FDAM-UL Node Sensitivity: 3 to 8 SOC Clients',
             fontsize=14, fontweight='bold')

metrics    = ['FS_mean', 'RS_mean', 'MIA_mean']
stds       = ['FS_std',  'RS_std',  'MIA_std']
titles     = ['Forgetting Score (FS)', 
              'Retention Score (RS)',
              'MIA AUC']
ylabels    = ['FS', 'RS', 'MIA AUC']
colors     = {'CICIDS2017': '#2563EB', 'UNSW-NB15': '#0891B2'}
ideal      = [1.0, 1.0, 0.5]
ideal_lbl  = ['FS=1.0 (perfect)', 
              'RS=1.0 (no damage)',
              'MIA=0.5 (certified)']

for ax, metric, std_col, title, ylabel, id_val, id_lbl in zip(
        axes, metrics, stds, titles, ylabels, ideal, ideal_lbl):

    for ds in ['CICIDS2017', 'UNSW-NB15']:
        sub = df_sum[df_sum['Dataset']==ds].sort_values('n_clients')
        if sub.empty:
            continue
        x   = sub['n_clients'].values
        y   = sub[metric].values
        err = sub[std_col].values
        ax.plot(x, y, marker='o', linewidth=2.5, markersize=7,
                label=ds, color=colors[ds])
        ax.fill_between(x, y-err, y+err,
                        alpha=0.15, color=colors[ds])

    # Ideal line
    ax.axhline(y=id_val, color='green', linestyle='--',
               linewidth=1.5, alpha=0.7, label=id_lbl)

    ax.set_xlabel('Number of SOC Clients', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xticks(list(SOC_COUNTS))
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig('node_sensitivity_3to8_graph.png',
            dpi=150, bbox_inches='tight')
print("Saved node_sensitivity_3to8_graph.png")
print("\nDone")