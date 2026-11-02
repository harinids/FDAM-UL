import sys, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
sys.path.insert(0, r'C:\Users\ASHRITHA\FDAM-UL')

from federated import SOCClient, FederatedServer
from forget import construct_forget_set
from unlearn import (unlearn_exact_influence,
                     unlearn_gradient_ascent_ewc,
                     unlearn_full_client)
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

def quick_experiment(X, y, sev, seed=42):
    """Single severity experiment — fast version (2 rounds only)."""
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    n_socs      = 5

    idx   = rng.permutation(len(y))
    parts = np.array_split(idx, 3)

    server   = FederatedServer(model_shape, seed=seed)
    c_splits = dirichlet_client_split(
        X[parts[0]], y[parts[0]], n_clients=n_socs, alpha=0.5, seed=seed)
    clients0 = [SOCClient(cid, Xc, yc)
                for cid, (Xc, yc) in enumerate(c_splits)]
    for r in range(3):   # 3 rounds only
        server.run_round(clients0, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+r)

    Xi, yi   = X[parts[1]], y[parts[1]]
    n_hold   = max(20, int(0.1 * len(yi)))
    hold_idx = rng.choice(len(yi), size=n_hold, replace=False)
    mask     = np.ones(len(yi), dtype=bool)
    mask[hold_idx] = False
    X_hold, y_hold = Xi[hold_idx], yi[hold_idx]
    Xi, yi         = Xi[mask], yi[mask]

    c_splits = dirichlet_client_split(
        Xi, yi, n_clients=n_socs, alpha=0.5, seed=seed+1)
    clients  = [SOCClient(cid, Xc, yc)
                for cid, (Xc, yc) in enumerate(c_splits)]
    pooled_X         = np.vstack([c.X for c in clients])
    pooled_y         = np.concatenate([c.y for c in clients])
    pooled_client_id = np.concatenate(
        [np.full(len(c.y), c.id) for c in clients])

    for r in range(3):   # 3 rounds only
        server.run_round(clients, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+10+r)

    unique, counts = np.unique(yi, return_counts=True)
    target_class   = int(unique[np.argmin(counts)])
    counts_per_soc = [
        (cid, int(np.sum((pooled_y == target_class) &
                         (pooled_client_id == cid))))
        for cid in range(n_socs)]
    target_soc = max(counts_per_soc, key=lambda t: t[1])[0]

    forget_idx, retain_idx = construct_forget_set(
        sev, target_class, target_soc,
        pooled_X, pooled_y, pooled_client_id)

    X_forget = pooled_X[forget_idx]
    y_forget = pooled_y[forget_idx]
    X_retain = pooled_X[retain_idx]
    y_retain = pooled_y[retain_idx]

    if len(X_forget) == 0:
        return None

    m_before       = server.global_model.clone()
    acc_bef_forget = accuracy(m_before, X_forget, y_forget)
    acc_bef_retain = accuracy(m_before, X_retain, y_retain)

    if sev == "low":
        server.global_model = unlearn_exact_influence(
            server.global_model, X_forget, y_forget)
    elif sev == "medium":
        server.global_model = unlearn_gradient_ascent_ewc(
            server.global_model, X_forget, y_forget,
            X_retain, y_retain,
            steps=10, lr=0.03, ewc_lambda=50.0, seed=seed)
    else:
        server.global_model = unlearn_full_client(
            server, clients, target_soc,
            lr=0.05, epochs=3, mu=0.01,
            rounds=3, seed=seed)

    acc_aft_forget = accuracy(server.global_model, X_forget, y_forget)
    acc_aft_retain = accuracy(server.global_model, X_retain, y_retain)

    fs = float(max(0.0, (acc_bef_forget - acc_aft_forget)
               / acc_bef_forget)) if acc_bef_forget > 1e-9 else 1.0
    rs = float(max(0.0, acc_aft_retain / acc_bef_retain)
               ) if acc_bef_retain > 1e-9 else 1.0

    n_take  = min(len(X_forget), len(X_hold))
    mia_auc = membership_inference_attack(
        server.global_model,
        X_forget[:n_take], y_forget[:n_take],
        X_hold[:n_take],   y_hold[:n_take],
        seed=seed) if n_take >= 10 else 0.5

    eps  = epsilon_forgetting_bound(server.global_model, m_before)
    cert = stability_plasticity_controller(fs, rs, mia_auc, eps)

    return {"FS": round(fs,4), "RS": round(rs,4),
            "MIA": round(mia_auc,4), "Eps": round(eps,4),
            "Certified": cert['certified']}


# Threshold grid
thresholds = [(0.10,0.30),(0.15,0.40),(0.20,0.50),
              (0.25,0.60),(0.30,0.70)]

rows = []
for ds_name, X, y in [("CICIDS2017", X_c, y_c),
                       ("UNSW-NB15",  X_u, y_u)]:
    for lt, ht in thresholds:
        print(f"{ds_name} thresh=({lt},{ht})", end=' ', flush=True)
        for sev in ["low","medium","high"]:
            r = quick_experiment(X, y, sev, seed=42)
            if r:
                rows.append({"Dataset": ds_name,
                             "Low Thresh": lt,
                             "High Thresh": ht,
                             "Severity": sev, **r})
                print(f"{sev}:FS={r['FS']:.2f}", end=' ', flush=True)
        print()

df = pd.DataFrame(rows)
print("\nTHRESHOLD CALIBRATION RESULTS:")
print(df.to_string(index=False))
df.to_csv("item1_thresholds.csv", index=False)

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Item 1: Threshold Calibration", fontweight='bold')
labels = [f"({lt},{ht})" for lt,ht in thresholds]
colors = {"CICIDS2017":"steelblue","UNSW-NB15":"coral"}

for ax, metric in zip(axes, ["FS","RS","MIA"]):
    for ds in ["CICIDS2017","UNSW-NB15"]:
        vals = []
        for lt,ht in thresholds:
            sub = df[(df['Dataset']==ds) &
                     (df['Low Thresh']==lt) &
                     (df['High Thresh']==ht)]
            vals.append(pd.to_numeric(
                sub[metric], errors='coerce').mean())
        ax.plot(labels, vals, marker='o',
                label=ds, color=colors[ds], linewidth=2)
    ax.set_title(metric, fontweight='bold')
    ax.set_ylim(0, 1.2)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15)

plt.tight_layout()
plt.savefig('item1_plot.png', dpi=150)
plt.show()
print("✅ Done — item1_thresholds.csv + item1_plot.png")