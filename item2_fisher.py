# ============================================================
# ITEM 4 — Drift-Segmented Checkpointing
# Our proposed main contribution
# ============================================================

import sys, warnings, copy, numpy as np, pandas as pd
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
print("✅ Loaded")

# ============================================================
# DRIFT-SEGMENTED CHECKPOINT MANAGER
# ============================================================

class DriftCheckpointManager:
    def __init__(self):
        self.checkpoints = []

    def save(self, model, segment_idx, drift_delta,
             X_segment, y_segment):
        self.checkpoints.append({
            "segment_idx":  segment_idx,
            "drift_delta":  drift_delta,
            "flat_params":  model.get_flat_params().copy(),
            "X_segment":    X_segment.copy(),
            "y_segment":    y_segment.copy(),
        })
        print(f"    [Checkpoint saved] segment={segment_idx} "
              f"delta={drift_delta:.3f} "
              f"total={len(self.checkpoints)}")

    def get_checkpoint_before(self, segment_idx):
        candidates = [c for c in self.checkpoints
                      if c['segment_idx'] < segment_idx]
        if not candidates:
            return self.checkpoints[0] if self.checkpoints else None
        return max(candidates,
                   key=lambda c: c['segment_idx'])


# ============================================================
# BASELINE: Standard Full-Client Unlearning
# ============================================================

def run_baseline(X, y, dataset_name, n_segments=5,
                 n_socs=5, seed=42):
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)

    sorted_idx = np.argsort(y)
    segments   = np.array_split(sorted_idx, n_segments)
    server     = FederatedServer(model_shape, seed=seed)

    seg_clients = []
    seg_data    = []

    for seg_i, seg_idx in enumerate(segments):
        rng.shuffle(seg_idx)
        X_seg, y_seg = X[seg_idx], y[seg_idx]

        c_splits = dirichlet_client_split(
            X_seg, y_seg, n_clients=n_socs,
            alpha=0.5, seed=seed+seg_i)
        clients = [SOCClient(cid, Xc, yc)
                   for cid, (Xc, yc) in enumerate(c_splits)]

        for r in range(3):
            server.run_round(clients, lr=0.08, epochs=3,
                             mu=0.01, seed=seed+seg_i*10+r)

        seg_clients.append(clients)
        seg_data.append((X_seg, y_seg))

    # Pick forget target: most frequent class in segment 1
    target_seg     = 1
    target_soc     = 0
    c_tgt          = seg_clients[target_seg]
    pooled_X_tgt   = np.vstack([c.X for c in c_tgt])
    pooled_y_tgt   = np.concatenate([c.y for c in c_tgt])
    pooled_cid_tgt = np.concatenate(
        [np.full(len(c.y), c.id) for c in c_tgt])

    unique, counts = np.unique(pooled_y_tgt, return_counts=True)
    target_class   = int(unique[np.argmax(counts)])

    forget_mask = ((pooled_y_tgt == target_class) &
                   (pooled_cid_tgt == target_soc))
    if forget_mask.sum() == 0:
        forget_mask = pooled_y_tgt == target_class

    retain_mask = ~forget_mask
    X_forget    = pooled_X_tgt[forget_mask]
    y_forget    = pooled_y_tgt[forget_mask]
    X_retain    = pooled_X_tgt[retain_mask]
    y_retain    = pooled_y_tgt[retain_mask]

    if len(X_forget) == 0:
        print(f"  [Baseline] No forget samples — skipping")
        return None

    model_before   = server.global_model.clone()
    acc_bef_forget = accuracy(model_before, X_forget, y_forget)
    acc_bef_retain = accuracy(model_before, X_retain, y_retain)

    print(f"  [Baseline] forget_size={len(X_forget)} "
          f"target_class={target_class} "
          f"acc_before={acc_bef_forget:.3f}")

    # Remove target client, retrain all segments from scratch
    print(f"  [Baseline] Retraining without client "
          f"{target_soc}...")
    new_server = FederatedServer(model_shape, seed=seed)
    for seg_i in range(n_segments):
        retain_clients = [
            c for c in seg_clients[seg_i]
            if not (seg_i == target_seg and
                    c.id == target_soc)]
        for r in range(3):
            new_server.run_round(
                retain_clients, lr=0.08, epochs=3,
                mu=0.01, seed=seed+seg_i*10+r)

    m_after        = new_server.global_model
    acc_aft_forget = accuracy(m_after, X_forget, y_forget)
    acc_aft_retain = accuracy(m_after, X_retain, y_retain)

    fs = float(max(0.0,
               (acc_bef_forget - acc_aft_forget)
               / acc_bef_forget)
               ) if acc_bef_forget > 1e-9 else 1.0
    rs = float(max(0.0, acc_aft_retain / acc_bef_retain)
               ) if acc_bef_retain > 1e-9 else 1.0

    rng2    = np.random.default_rng(seed+777)
    n_hold  = min(len(X_forget), 50)
    hld_idx = rng2.choice(len(X_retain), size=n_hold,
                           replace=False)
    n_take  = min(len(X_forget), n_hold)
    mia_auc = membership_inference_attack(
        m_after,
        X_forget[:n_take], y_forget[:n_take],
        X_retain[hld_idx[:n_take]],
        y_retain[hld_idx[:n_take]],
        seed=seed) if n_take >= 10 else 0.5

    eps  = epsilon_forgetting_bound(m_after, model_before)
    cert = stability_plasticity_controller(
        fs, rs, mia_auc, eps)

    print(f"  [Baseline] acc_forget: "
          f"{acc_bef_forget:.3f} → {acc_aft_forget:.3f}")
    print(f"  [Baseline] FS={fs:.4f} RS={rs:.4f} "
          f"MIA={mia_auc:.4f} eps={eps:.4f} "
          f"certified={cert['certified']}")

    return {
        "method":            "Baseline (Full Client)",
        "forget_size":       len(X_forget),
        "acc_forget_before": round(acc_bef_forget, 4),
        "acc_forget_after":  round(acc_aft_forget, 4),
        "FS":                round(fs,      4),
        "RS":                round(rs,      4),
        "MIA":               round(mia_auc, 4),
        "Epsilon":           round(eps,     4),
        "Certified":         cert['certified'],
    }


# ============================================================
# PROPOSED: Drift-Segmented Checkpointing Unlearning
# ============================================================

def run_drift_segmented(X, y, dataset_name, n_segments=5,
                        n_socs=5, seed=42):
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)

    sorted_idx = np.argsort(y)
    segments   = np.array_split(sorted_idx, n_segments)
    server     = FederatedServer(model_shape, seed=seed)
    adwin      = SimpleADWIN(delta_confidence=0.05, min_window=2)
    ckpt_mgr   = DriftCheckpointManager()

    seg_clients = []
    seg_data    = []
    prev_X      = None

    # Save initial checkpoint before any training
    ckpt_mgr.save(server.global_model, 0, 0.0,
                  X[:10], y[:10])
    print(f"  [Checkpoint-0] Initial model saved")
    print(f"\n  [Training with drift-segmented checkpointing]")

    for seg_i, seg_idx in enumerate(segments):
        rng.shuffle(seg_idx)
        X_seg, y_seg = X[seg_idx], y[seg_idx]

        # Detect drift and save checkpoint
        if prev_X is not None:
            pre_preds    = server.global_model.predict(X_seg)
            error_stream = (pre_preds != y_seg).astype(float)
            drift_flagged = False
            for err in error_stream:
                if adwin.update(float(err)):
                    drift_flagged = True

            if drift_flagged:
                delta, _, _ = measure_drift_magnitude(
                    prev_X, X_seg)
                ckpt_mgr.save(server.global_model,
                              seg_i, delta, X_seg, y_seg)

        # Train on this segment
        c_splits = dirichlet_client_split(
            X_seg, y_seg, n_clients=n_socs,
            alpha=0.5, seed=seed+seg_i)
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

    print(f"\n  Total drift checkpoints: "
          f"{len(ckpt_mgr.checkpoints)}")

    # Pick forget target: most frequent class in segment 1
    target_seg     = 1
    target_soc     = 0
    c_tgt          = seg_clients[target_seg]
    pooled_X_tgt   = np.vstack([c.X for c in c_tgt])
    pooled_y_tgt   = np.concatenate([c.y for c in c_tgt])
    pooled_cid_tgt = np.concatenate(
        [np.full(len(c.y), c.id) for c in c_tgt])

    unique, counts = np.unique(pooled_y_tgt, return_counts=True)
    target_class   = int(unique[np.argmax(counts)])

    forget_mask = ((pooled_y_tgt == target_class) &
                   (pooled_cid_tgt == target_soc))
    if forget_mask.sum() == 0:
        forget_mask = pooled_y_tgt == target_class

    retain_mask = ~forget_mask
    X_forget    = pooled_X_tgt[forget_mask]
    y_forget    = pooled_y_tgt[forget_mask]
    X_retain    = pooled_X_tgt[retain_mask]
    y_retain    = pooled_y_tgt[retain_mask]

    if len(X_forget) == 0:
        print("  No forget samples found — skipping")
        return None

    model_before   = server.global_model.clone()
    acc_bef_forget = accuracy(model_before, X_forget, y_forget)
    acc_bef_retain = accuracy(model_before, X_retain, y_retain)

    print(f"\n  [Unlearning Request]")
    print(f"  target_seg={target_seg} "
          f"target_class={target_class} "
          f"forget_size={len(X_forget)}")
    print(f"  acc_forget_before={acc_bef_forget:.3f} "
          f"acc_retain_before={acc_bef_retain:.3f}")

    # Roll back to checkpoint just before target segment
    ckpt = ckpt_mgr.get_checkpoint_before(target_seg)
    print(f"  [Rolling back] to checkpoint "
          f"segment={ckpt['segment_idx']} "
          f"delta={ckpt['drift_delta']:.3f}")

    restore_server = FederatedServer(model_shape, seed=seed)
    restore_server.global_model.set_flat_params(
        ckpt['flat_params'].copy())

    acc_rolled = accuracy(restore_server.global_model,
                          X_forget, y_forget)
    print(f"  [After rollback] acc_forget={acc_rolled:.3f}")

    # Retrain on target segment WITHOUT forget data
    print(f"  [Retraining] segment {target_seg} "
          f"excluding forget data...")
    retain_clients = [SOCClient(c.id, c.X, c.y)
                      for c in seg_clients[target_seg]
                      if c.id != target_soc]
    if len(X_retain) > 10:
        retain_clients.append(
            SOCClient(target_soc, X_retain, y_retain))

    for r in range(5):
        restore_server.run_round(
            retain_clients, lr=0.08, epochs=3,
            mu=0.01, seed=seed+r)

    # Continue on post-drift segments untouched
    print(f"  [Continuing] post-drift segments...")
    for seg_i in range(target_seg + 1, n_segments):
        for r in range(3):
            restore_server.run_round(
                seg_clients[seg_i], lr=0.08,
                epochs=3, mu=0.01,
                seed=seed+seg_i*10+r)
        acc_post = accuracy(restore_server.global_model,
                            *seg_data[seg_i])
        print(f"  [Seg-{seg_i+1}] acc={acc_post:.3f}")

    # Verification
    m_after        = restore_server.global_model
    acc_aft_forget = accuracy(m_after, X_forget, y_forget)
    acc_aft_retain = accuracy(m_after, X_retain, y_retain)

    fs = float(max(0.0,
               (acc_bef_forget - acc_aft_forget)
               / acc_bef_forget)
               ) if acc_bef_forget > 1e-9 else 1.0
    rs = float(max(0.0, acc_aft_retain / acc_bef_retain)
               ) if acc_bef_retain > 1e-9 else 1.0

    rng2    = np.random.default_rng(seed+999)
    n_hold  = min(len(X_forget), 50)
    hld_idx = rng2.choice(len(X_retain), size=n_hold,
                           replace=False)
    n_take  = min(len(X_forget), n_hold)
    mia_auc = membership_inference_attack(
        m_after,
        X_forget[:n_take], y_forget[:n_take],
        X_retain[hld_idx[:n_take]],
        y_retain[hld_idx[:n_take]],
        seed=seed) if n_take >= 10 else 0.5

    eps  = epsilon_forgetting_bound(m_after, model_before)
    cert = stability_plasticity_controller(
        fs, rs, mia_auc, eps)

    print(f"\n  [FINAL RESULT]")
    print(f"  acc_forget : {acc_bef_forget:.3f} "
          f"→ {acc_aft_forget:.3f}")
    print(f"  acc_retain : {acc_bef_retain:.3f} "
          f"→ {acc_aft_retain:.3f}")
    print(f"  FS={fs:.4f} RS={rs:.4f} MIA={mia_auc:.4f} "
          f"eps={eps:.4f} certified={cert['certified']}")

    return {
        "method":            "Drift-Segmented Checkpointing (Ours)",
        "forget_size":       len(X_forget),
        "acc_forget_before": round(acc_bef_forget, 4),
        "acc_forget_after":  round(acc_aft_forget, 4),
        "FS":                round(fs,      4),
        "RS":                round(rs,      4),
        "MIA":               round(mia_auc, 4),
        "Epsilon":           round(eps,     4),
        "Certified":         cert['certified'],
    }


# ============================================================
# RUN BOTH DATASETS
# ============================================================

all_results = []

for ds_name, X, y in [("CICIDS2017", X_c, y_c),
                       ("UNSW-NB15",  X_u, y_u)]:
    print(f"\n{'='*60}")
    print(f"  Dataset: {ds_name}")
    print(f"{'='*60}")

    print("\n--- BASELINE (Full Client Unlearning) ---")
    b = run_baseline(X, y, ds_name, seed=42)
    if b:
        b['Dataset'] = ds_name
        all_results.append(b)

    print("\n--- PROPOSED (Drift-Segmented Checkpointing) ---")
    p = run_drift_segmented(X, y, ds_name, seed=42)
    if p:
        p['Dataset'] = ds_name
        all_results.append(p)

# ============================================================
# COMPARISON TABLE
# ============================================================

df = pd.DataFrame(all_results)
print("\n" + "="*60)
print("BASELINE vs PROPOSED — FINAL COMPARISON")
print("="*60)
print(df.to_string(index=False))
df.to_csv("item4_comparison.csv", index=False)
print("\n✅ Saved item4_comparison.csv")

# ============================================================
# PLOT
# ============================================================

datasets = df['Dataset'].unique().tolist()
x        = np.arange(len(datasets))
width    = 0.35
colors   = {
    "Baseline (Full Client)":
        "crimson",
    "Drift-Segmented Checkpointing (Ours)":
        "steelblue"
}

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle(
    "Item 4: Baseline vs Drift-Segmented Checkpointing",
    fontsize=13, fontweight='bold')

for ax, metric in zip(axes, ['FS', 'RS', 'MIA']):
    for offset, method in zip(
            [-width/2, width/2],
            ["Baseline (Full Client)",
             "Drift-Segmented Checkpointing (Ours)"]):
        vals = []
        for ds in datasets:
            row = df[(df['Dataset'] == ds) &
                     (df['method'] == method)]
            vals.append(float(row[metric].values[0])
                        if not row.empty else 0)
        bars = ax.bar(x + offset, vals, width,
                      label=method.split("(")[0].strip(),
                      color=colors[method], alpha=0.85)
        ax.bar_label(bars, fmt='%.3f',
                     padding=2, fontsize=8)

    ax.set_title(metric, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Score")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('item4_comparison_plot.png', dpi=150)
plt.show()
print("✅ item4_comparison_plot.png saved")
print("\n🎉 Item 4 COMPLETE — Main Contribution Done")