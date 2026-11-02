# ============================================================
# ITEM 4 — Drift-Segmented Checkpointing (Main Contribution)
# ============================================================

import sys, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
sys.path.insert(0, r'C:\Users\ASHRITHA\FDAM-UL')

from federated import SOCClient, FederatedServer
from drift import SimpleADWIN, measure_drift_magnitude
from verify import (accuracy, membership_inference_attack,
                    epsilon_forgetting_bound,
                    stability_plasticity_controller)
from data import dirichlet_client_split

print("Loading cache...")
X_c = np.load('cicids_X.npy')
y_c = np.load('cicids_y.npy')
X_u = np.load('unsw_X.npy')
y_u = np.load('unsw_y.npy')
print("Loaded — FILE VERSION: FIXED")


class DriftCheckpointManager:
    def __init__(self):
        self.checkpoints = []

    def save(self, model, segment_idx, drift_delta, X_seg, y_seg):
        self.checkpoints.append({
            "segment_idx": segment_idx,
            "drift_delta": drift_delta,
            "flat_params": model.get_flat_params().copy(),
            "X_segment":   X_seg.copy(),
            "y_segment":   y_seg.copy(),
        })
        print(f"    [Checkpoint saved] segment={segment_idx} "
              f"delta={drift_delta:.3f} total={len(self.checkpoints)}")

    def get_checkpoint_before(self, segment_idx):
        candidates = [c for c in self.checkpoints
                      if c['segment_idx'] < segment_idx]
        if not candidates:
            return self.checkpoints[0] if self.checkpoints else None
        return max(candidates, key=lambda c: c['segment_idx'])


def pick_target_class(model, pX, py, min_samples=10):
    """Pick the class the model knows best (highest accuracy)."""
    unique = np.unique(py)
    best_cls, best_acc = unique[0], -1.0
    for cls in unique:
        mask = py == cls
        if mask.sum() < min_samples:
            continue
        acc_cls = accuracy(model, pX[mask], py[mask])
        if acc_cls > best_acc:
            best_acc = acc_cls
            best_cls = cls
    return int(best_cls), best_acc


def run_baseline(X, y, dataset_name, n_segments=5, n_socs=5, seed=42):
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)

    sorted_idx  = np.argsort(y)
    segments    = np.array_split(sorted_idx, n_segments)
    server      = FederatedServer(model_shape, seed=seed)
    seg_clients = []

    for seg_i, seg_idx in enumerate(segments):
        rng.shuffle(seg_idx)
        X_seg, y_seg = X[seg_idx], y[seg_idx]
        c_splits = dirichlet_client_split(
            X_seg, y_seg, n_clients=n_socs, alpha=0.5, seed=seed+seg_i)
        clients = [SOCClient(cid, Xc, yc)
                   for cid, (Xc, yc) in enumerate(c_splits)]
        for r in range(3):
            server.run_round(clients, lr=0.08, epochs=3,
                             mu=0.01, seed=seed+seg_i*10+r)
        seg_clients.append(clients)

    target_seg     = 1
    target_soc     = 0
    c_tgt          = seg_clients[target_seg]
    pX  = np.vstack([c.X for c in c_tgt])
    py  = np.concatenate([c.y for c in c_tgt])
    pc  = np.concatenate([np.full(len(c.y), c.id) for c in c_tgt])

    tc, best_acc = pick_target_class(server.global_model, pX, py)

    fm = (py == tc) & (pc == target_soc)
    if fm.sum() == 0:
        fm = py == tc
    rm = ~fm

    X_forget = pX[fm]; y_forget = py[fm]
    X_retain = pX[rm]; y_retain = py[rm]

    if len(X_forget) == 0:
        print("  [Baseline] No forget samples")
        return None

    m_before  = server.global_model.clone()
    acc_bef_f = accuracy(m_before, X_forget, y_forget)
    acc_bef_r = accuracy(m_before, X_retain, y_retain)

    print(f"  [Baseline] forget={len(X_forget)} class={tc} "
          f"acc_before={acc_bef_f:.3f}")

    new_server = FederatedServer(model_shape, seed=seed)
    for seg_i in range(n_segments):
        rc = [c for c in seg_clients[seg_i]
              if not (seg_i == target_seg and c.id == target_soc)]
        for r in range(3):
            new_server.run_round(rc, lr=0.08, epochs=3,
                                 mu=0.01, seed=seed+seg_i*10+r)

    m_after   = new_server.global_model
    acc_aft_f = accuracy(m_after, X_forget, y_forget)
    acc_aft_r = accuracy(m_after, X_retain, y_retain)

    fs = float(max(0.0, (acc_bef_f - acc_aft_f) / acc_bef_f)
               ) if acc_bef_f > 1e-9 else 1.0
    rs = float(max(0.0, acc_aft_r / acc_bef_r)
               ) if acc_bef_r > 1e-9 else 1.0

    rng2   = np.random.default_rng(seed+777)
    n_hold = min(len(X_forget), 50)
    hi     = rng2.choice(len(X_retain), size=n_hold, replace=False)
    n_take = min(len(X_forget), n_hold)
    mia = membership_inference_attack(
        m_after,
        X_forget[:n_take], y_forget[:n_take],
        X_retain[hi[:n_take]], y_retain[hi[:n_take]],
        seed=seed) if n_take >= 10 else 0.5

    eps  = epsilon_forgetting_bound(m_after, m_before)
    cert = stability_plasticity_controller(fs, rs, mia, eps)

    print(f"  [Baseline] acc_forget: {acc_bef_f:.3f} → {acc_aft_f:.3f}")
    print(f"  [Baseline] FS={fs:.4f} RS={rs:.4f} "
          f"MIA={mia:.4f} certified={cert['certified']}")

    return {"method": "Baseline (Full Client)",
            "forget_size": len(X_forget),
            "acc_forget_before": round(acc_bef_f, 4),
            "acc_forget_after":  round(acc_aft_f, 4),
            "FS": round(fs, 4), "RS": round(rs, 4),
            "MIA": round(mia, 4), "Epsilon": round(eps, 4),
            "Certified": cert['certified']}


def run_drift_segmented(X, y, dataset_name,
                        n_segments=5, n_socs=5, seed=42):
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)

    sorted_idx  = np.argsort(y)
    segments    = np.array_split(sorted_idx, n_segments)
    server      = FederatedServer(model_shape, seed=seed)
    adwin       = SimpleADWIN(delta_confidence=0.05, min_window=2)
    ckpt_mgr    = DriftCheckpointManager()
    seg_clients = []
    seg_data    = []
    prev_X      = None

    ckpt_mgr.save(server.global_model, 0, 0.0, X[:10], y[:10])
    print(f"  [Checkpoint-0] Initial model saved")
    print(f"  [Training with drift-segmented checkpointing]")

    for seg_i, seg_idx in enumerate(segments):
        rng.shuffle(seg_idx)
        X_seg, y_seg = X[seg_idx], y[seg_idx]

        if prev_X is not None:
            pre_preds    = server.global_model.predict(X_seg)
            err_stream   = (pre_preds != y_seg).astype(float)
            drift_flagged = False
            for e in err_stream:
                if adwin.update(float(e)):
                    drift_flagged = True
            if drift_flagged:
                delta, _, _ = measure_drift_magnitude(prev_X, X_seg)
                ckpt_mgr.save(server.global_model,
                              seg_i, delta, X_seg, y_seg)

        c_splits = dirichlet_client_split(
            X_seg, y_seg, n_clients=n_socs, alpha=0.5, seed=seed+seg_i)
        clients = [SOCClient(cid, Xc, yc)
                   for cid, (Xc, yc) in enumerate(c_splits)]
        for r in range(3):
            server.run_round(clients, lr=0.08, epochs=3,
                             mu=0.01, seed=seed+seg_i*10+r)

        acc = accuracy(server.global_model, X_seg, y_seg)
        print(f"  [Segment-{seg_i+1}] acc={acc:.3f} "
              f"checkpoints={len(ckpt_mgr.checkpoints)}")

        seg_clients.append(clients)
        seg_data.append((X_seg, y_seg))
        prev_X = X_seg

    print(f"  Total checkpoints: {len(ckpt_mgr.checkpoints)}")

    target_seg = 1
    target_soc = 0
    c_tgt      = seg_clients[target_seg]
    pX  = np.vstack([c.X for c in c_tgt])
    py  = np.concatenate([c.y for c in c_tgt])
    pc  = np.concatenate([np.full(len(c.y), c.id) for c in c_tgt])

    tc, best_acc = pick_target_class(server.global_model, pX, py)

    fm = (py == tc) & (pc == target_soc)
    if fm.sum() == 0:
        fm = py == tc
    rm = ~fm

    X_forget = pX[fm]; y_forget = py[fm]
    X_retain = pX[rm]; y_retain = py[rm]

    if len(X_forget) == 0:
        print("  No forget samples found")
        return None

    m_before  = server.global_model.clone()
    acc_bef_f = accuracy(m_before, X_forget, y_forget)
    acc_bef_r = accuracy(m_before, X_retain, y_retain)

    print(f"\n  [Unlearning Request]")
    print(f"  target_seg={target_seg} class={tc} "
          f"forget_size={len(X_forget)}")
    print(f"  acc_forget_before={acc_bef_f:.3f} "
          f"(model knows this class well)")

    ckpt = ckpt_mgr.get_checkpoint_before(target_seg)
    print(f"  [Rolling back] to checkpoint "
          f"segment={ckpt['segment_idx']} "
          f"delta={ckpt['drift_delta']:.3f}")

    restore = FederatedServer(model_shape, seed=seed)
    restore.global_model.set_flat_params(ckpt['flat_params'].copy())

    acc_rolled = accuracy(restore.global_model, X_forget, y_forget)
    print(f"  [After rollback] acc_forget={acc_rolled:.3f}")

    print(f"  [Retraining] segment {target_seg} without forget data...")
    rc = [SOCClient(c.id, c.X, c.y)
          for c in seg_clients[target_seg]
          if c.id != target_soc]
    if len(X_retain) > 10:
        rc.append(SOCClient(target_soc, X_retain, y_retain))
    for r in range(5):
        restore.run_round(rc, lr=0.08, epochs=3,
                          mu=0.01, seed=seed+r)

    print(f"  [Continuing] post-drift segments...")
    for seg_i in range(target_seg + 1, n_segments):
        for r in range(3):
            restore.run_round(seg_clients[seg_i], lr=0.08,
                              epochs=3, mu=0.01,
                              seed=seed+seg_i*10+r)
        ap = accuracy(restore.global_model, *seg_data[seg_i])
        print(f"  [Seg-{seg_i+1}] acc={ap:.3f}")

    m_after   = restore.global_model
    acc_aft_f = accuracy(m_after, X_forget, y_forget)
    acc_aft_r = accuracy(m_after, X_retain, y_retain)

    fs = float(max(0.0, (acc_bef_f - acc_aft_f) / acc_bef_f)
               ) if acc_bef_f > 1e-9 else 1.0
    rs = float(max(0.0, acc_aft_r / acc_bef_r)
               ) if acc_bef_r > 1e-9 else 1.0

    rng2   = np.random.default_rng(seed+999)
    n_hold = min(len(X_forget), 50)
    hi     = rng2.choice(len(X_retain), size=n_hold, replace=False)
    n_take = min(len(X_forget), n_hold)
    mia = membership_inference_attack(
        m_after,
        X_forget[:n_take], y_forget[:n_take],
        X_retain[hi[:n_take]], y_retain[hi[:n_take]],
        seed=seed) if n_take >= 10 else 0.5

    eps  = epsilon_forgetting_bound(m_after, m_before)
    cert = stability_plasticity_controller(fs, rs, mia, eps)

    print(f"\n  [FINAL RESULT]")
    print(f"  acc_forget : {acc_bef_f:.3f} → {acc_aft_f:.3f}")
    print(f"  acc_retain : {acc_bef_r:.3f} → {acc_aft_r:.3f}")
    print(f"  FS={fs:.4f} RS={rs:.4f} MIA={mia:.4f} "
          f"eps={eps:.4f} certified={cert['certified']}")

    return {"method": "Drift-Segmented Checkpointing (Ours)",
            "forget_size": len(X_forget),
            "acc_forget_before": round(acc_bef_f, 4),
            "acc_forget_after":  round(acc_aft_f, 4),
            "FS": round(fs, 4), "RS": round(rs, 4),
            "MIA": round(mia, 4), "Epsilon": round(eps, 4),
            "Certified": cert['certified']}


all_results = []

for ds_name, X, y in [("CICIDS2017", X_c, y_c),
                       ("UNSW-NB15",  X_u, y_u)]:
    print(f"\n{'='*60}")
    print(f"Dataset: {ds_name}")
    print(f"{'='*60}")

    print("\n--- BASELINE ---")
    b = run_baseline(X, y, ds_name, seed=42)
    if b:
        b['Dataset'] = ds_name
        all_results.append(b)

    print("\n--- PROPOSED ---")
    p = run_drift_segmented(X, y, ds_name, seed=42)
    if p:
        p['Dataset'] = ds_name
        all_results.append(p)

df = pd.DataFrame(all_results)
print("\n" + "="*60)
print("FINAL COMPARISON TABLE")
print("="*60)
print(df.to_string(index=False))
df.to_csv("item4_comparison.csv", index=False)
print("\nSaved item4_comparison.csv")

datasets = df['Dataset'].unique().tolist()
x = np.arange(len(datasets))
w = 0.35

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Item 4: Baseline vs Drift-Segmented Checkpointing",
             fontsize=13, fontweight='bold')

clrs = {"Baseline (Full Client)": "crimson",
        "Drift-Segmented Checkpointing (Ours)": "steelblue"}

for ax, metric in zip(axes, ['FS', 'RS', 'MIA']):
    for offset, method in zip([-w/2, w/2], list(clrs.keys())):
        vals = []
        for ds in datasets:
            row = df[(df['Dataset'] == ds) &
                     (df['method'] == method)]
            vals.append(float(row[metric].values[0])
                        if not row.empty else 0)
        bars = ax.bar(x + offset, vals, w,
                      label=method.split("(")[0].strip(),
                      color=clrs[method], alpha=0.85)
        ax.bar_label(bars, fmt='%.3f', padding=2, fontsize=8)
    ax.set_title(metric, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('item4_comparison_plot.png', dpi=150)
plt.show()
print("item4_comparison_plot.png saved")
print("\nItem 4 COMPLETE")