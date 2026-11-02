import sys, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
sys.path.insert(0, r'C:\Users\ASHRITHA\FDAM-UL')

from federated import SOCClient, FederatedServer
from unlearn import unlearn_full_client
from verify import accuracy, epsilon_forgetting_bound
from data import dirichlet_client_split

print("Loading cache...")
X_c = np.load('cicids_X.npy')
y_c = np.load('cicids_y.npy')
X_u = np.load('unsw_X.npy')
y_u = np.load('unsw_y.npy')
print("✅ Loaded")

def ablation_forget_size(X, y, dataset_name, fractions, seed=42):
    rng         = np.random.default_rng(seed)
    n_classes   = len(np.unique(y))
    model_shape = (X.shape[1], 64, 32, n_classes)
    n_socs      = 5
    results     = []

    # Split into train and test
    idx    = rng.permutation(len(y))
    parts  = np.array_split(idx, 2)
    server = FederatedServer(model_shape, seed=seed)

    # Initial training on part 0
    X0, y0   = X[parts[0]], y[parts[0]]
    c_splits = dirichlet_client_split(X0, y0, n_clients=n_socs,
                                      alpha=0.5, seed=seed)
    clients0 = [SOCClient(cid, Xc, yc)
                for cid, (Xc, yc) in enumerate(c_splits)]
    for r in range(3):
        server.run_round(clients0, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+r)

    # Train on part 1
    Xi, yi   = X[parts[1]], y[parts[1]]
    c_splits = dirichlet_client_split(Xi, yi, n_clients=n_socs,
                                      alpha=0.5, seed=seed+1)
    clients  = [SOCClient(cid, Xc, yc)
                for cid, (Xc, yc) in enumerate(c_splits)]
    pooled_X         = np.vstack([c.X for c in clients])
    pooled_y         = np.concatenate([c.y for c in clients])
    pooled_client_id = np.concatenate(
        [np.full(len(c.y), c.id) for c in clients])

    for r in range(3):
        server.run_round(clients, lr=0.08, epochs=3,
                         mu=0.01, seed=seed+10+r)

    # Pick most frequent class as forget target
    unique, counts = np.unique(yi, return_counts=True)
    target_class   = int(unique[np.argmax(counts)])
    target_soc     = 0

    all_forget_idx = np.where(
        (pooled_y == target_class) &
        (pooled_client_id == target_soc))[0]

    print(f"\n{dataset_name}: target_class={target_class} "
          f"total_forget_pool={len(all_forget_idx)}")

    for frac in fractions:
        n_forget   = max(1, int(frac * len(all_forget_idx)))
        forget_idx = all_forget_idx[:n_forget]
        retain_idx = np.setdiff1d(
            np.arange(len(pooled_y)), forget_idx)

        X_forget = pooled_X[forget_idx]
        y_forget = pooled_y[forget_idx]
        X_retain = pooled_X[retain_idx]
        y_retain = pooled_y[retain_idx]

        m_before       = server.global_model.clone()
        acc_bef        = accuracy(m_before, X_forget, y_forget)
        acc_bef_retain = accuracy(m_before, X_retain, y_retain)

        m_after = unlearn_full_client(
            server, clients, target_soc,
            lr=0.05, epochs=3, mu=0.01,
            rounds=3, seed=seed)

        acc_aft        = accuracy(m_after, X_forget, y_forget)
        acc_aft_retain = accuracy(m_after, X_retain, y_retain)

        fs = float(max(0.0, (acc_bef - acc_aft) / acc_bef)
                   ) if acc_bef > 1e-9 else 1.0
        rs = float(max(0.0, acc_aft_retain / acc_bef_retain)
                   ) if acc_bef_retain > 1e-9 else 1.0
        eps = epsilon_forgetting_bound(m_after, m_before)

        print(f"  frac={frac:.0%} n={n_forget:4d} "
              f"acc:{acc_bef:.3f}→{acc_aft:.3f} "
              f"FS={fs:.4f} RS={rs:.4f} eps={eps:.4f}")

        results.append({
            "Dataset":       dataset_name,
            "Fraction":      f"{frac:.0%}",
            "Forget Size":   n_forget,
            "Acc Before":    round(acc_bef, 4),
            "Acc After":     round(acc_aft, 4),
            "FS":            round(fs, 4),
            "RS":            round(rs, 4),
            "Epsilon":       round(eps, 4),
        })
    return results

fractions  = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
results_c  = ablation_forget_size(X_c, y_c, "CICIDS2017", fractions)
results_u  = ablation_forget_size(X_u, y_u, "UNSW-NB15",  fractions)
df         = pd.DataFrame(results_c + results_u)

print("\n" + "="*60)
print("ABLATION: FORGET SIZE vs FS")
print("="*60)
print(df.to_string(index=False))
df.to_csv("item3_ablation.csv", index=False)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Item 3: Full-Client Unlearning — Forget Size Ablation",
             fontweight='bold', fontsize=13)

for ax, dataset, color in zip(axes,
    ["CICIDS2017","UNSW-NB15"],
    ["steelblue","coral"]):
    sub = df[df['Dataset']==dataset]
    ax2 = ax.twinx()
    ax.bar(sub['Fraction'], sub['FS'],
           color=color, alpha=0.6, label='FS')
    ax2.plot(sub['Fraction'], sub['RS'],
             color='green', marker='s',
             linewidth=2, label='RS')
    ax.set_title(dataset, fontweight='bold')
    ax.set_xlabel("Forget Set Size (% of target class)")
    ax.set_ylabel("Forgetting Score (FS)", color=color)
    ax2.set_ylabel("Retention Score (RS)", color='green')
    ax.set_ylim(0, 1.1)
    ax2.set_ylim(0, 1.2)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, loc='upper right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('item3_ablation_plot.png', dpi=150)
plt.show()
print("✅ Done — item3_ablation.csv + item3_ablation_plot.png")