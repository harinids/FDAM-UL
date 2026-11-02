import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from scipy.stats import ks_2samp
import warnings
warnings.filterwarnings('ignore')

UNSW_DIR = r'C:\Users\ASHRITHA\FDAM-UL\data\unsw_nb15_csv'
OUT_DIR  = r'C:\Users\ASHRITHA\FDAM-UL'

print("=" * 60)
print("REBUILDING UNSW-NB15 — file order preserved")
print("=" * 60)

feat_file   = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
features_df = pd.read_csv(feat_file, encoding='cp1252')
col_names   = features_df['Name'].tolist()

SAMPLES_PER_FILE = 4000

unsw_seg_dfs  = []
unsw_seg_idxs = []

for file_i in range(1, 5):
    fpath = os.path.join(UNSW_DIR, f'UNSW-NB15_{file_i}.csv')
    df    = pd.read_csv(fpath, header=None, names=col_names,
                        encoding='utf-8', low_memory=False)
    print(f"  [File {file_i}] loaded: {df.shape}")

    df['attack_cat'] = (df['attack_cat'].astype(str)
                        .str.strip()
                        .replace({'nan': 'Normal', '': 'Normal'}))
    df.replace([float('inf'), float('-inf')], float('nan'),
               inplace=True)
    df.dropna(inplace=True)

    label_counts = df['attack_cat'].value_counts()
    print(f"  [File {file_i}] classes after clean: "
          f"{len(label_counts)} → {list(label_counts.index)}")

    if len(label_counts) == 0:
        print(f"  [File {file_i}] No valid labels — skipping")
        continue

    per_class = max(10, SAMPLES_PER_FILE // len(label_counts))

    sampled_parts = []
    for label in label_counts.index:
        subset = df[df['attack_cat'] == label]
        n_take = min(per_class, len(subset))
        if n_take > 0:
            sampled_parts.append(
                subset.sample(n=n_take, random_state=42+file_i))

    if not sampled_parts:
        print(f"  [File {file_i}] No samples — skipping")
        continue

    file_sampled = pd.concat(
        sampled_parts, ignore_index=True).sample(
        frac=1, random_state=42+file_i).reset_index(drop=True)

    print(f"  [File {file_i}] segment rows: {len(file_sampled)} "
          f"| classes: {file_sampled['attack_cat'].nunique()}")

    unsw_seg_dfs.append(file_sampled)
    unsw_seg_idxs.append(
        np.full(len(file_sampled), file_i-1, dtype=np.int32))

if not unsw_seg_dfs:
    print("ERROR: No UNSW segments loaded")
    exit(1)

unsw_ordered = pd.concat(unsw_seg_dfs, ignore_index=True)
file_index   = np.concatenate(unsw_seg_idxs)

print(f"\nTotal UNSW rows (ordered): {len(unsw_ordered)}")
print(f"Segment distribution: "
      f"{dict(zip(*np.unique(file_index, return_counts=True)))}")

X_unsw_raw = unsw_ordered.drop(
    columns=['attack_cat', 'label'], errors='ignore'
).select_dtypes(include=[np.number])
le_unsw    = LabelEncoder()
y_unsw     = le_unsw.fit_transform(unsw_ordered['attack_cat'])

scaler_unsw   = StandardScaler()
X_unsw_scaled = scaler_unsw.fit_transform(X_unsw_raw)

print(f"\nClasses: {list(le_unsw.classes_)}")

print("\nVerifying drift between UNSW segments:")
unique_segs = np.unique(file_index)
for i in range(len(unique_segs) - 1):
    mask_a = file_index == unique_segs[i]
    mask_b = file_index == unique_segs[i+1]
    rng    = np.random.default_rng(0)
    feats  = rng.choice(X_unsw_scaled.shape[1],
                        size=min(10, X_unsw_scaled.shape[1]),
                        replace=False)
    deltas = []
    for f in feats:
        stat, _ = ks_2samp(X_unsw_scaled[mask_a, f],
                            X_unsw_scaled[mask_b, f])
        deltas.append(stat)
    mean_delta = np.mean(deltas)
    print(f"  File {i+1} → {i+2}: "
          f"KS delta = {mean_delta:.4f} "
          f"{'✅ REAL DRIFT' if mean_delta > 0.10 else '⚠ LOW DRIFT'}")

np.save(os.path.join(OUT_DIR, 'unsw_X.npy'), X_unsw_scaled)
np.save(os.path.join(OUT_DIR, 'unsw_y.npy'), y_unsw)
np.save(os.path.join(OUT_DIR, 'unsw_files.npy'), file_index)

print(f"\n✅ UNSW-NB15 saved:")
print(f"   unsw_X.npy     shape={X_unsw_scaled.shape}")
print(f"   unsw_y.npy     shape={y_unsw.shape}")
print(f"   unsw_files.npy shape={file_index.shape}")
print("\nREBUILD COMPLETE")