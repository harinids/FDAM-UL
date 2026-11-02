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
print("REBUILDING UNSW-NB15 — all 4 files, temporal order")
print("=" * 60)

feat_file = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
col_names = pd.read_csv(feat_file, encoding='cp1252')['Name'].tolist()

# Normalise category names across files
# File 1 has 'Backdoors', Files 2-4 have 'Backdoor' — unify them
CAT_MAP = {
    'Backdoor':  'Backdoors',   # normalise spelling
    'backdoor':  'Backdoors',
    'backdoors': 'Backdoors',
    'nan':       None,           # will be dropped
    '':          None,
}

SAMPLES_PER_FILE = 4000
unsw_seg_dfs  = []
unsw_seg_idxs = []

for file_i in range(1, 5):
    fpath = os.path.join(UNSW_DIR, f'UNSW-NB15_{file_i}.csv')
    print(f"\n[File {file_i}] Loading...")
    df = pd.read_csv(fpath, header=None, names=col_names,
                     encoding='utf-8', low_memory=False)
    print(f"  Raw shape: {df.shape}")

    # Use ONLY attack rows — attack_cat is the label
    # Normal traffic rows have NaN in attack_cat
    df['attack_cat'] = df['attack_cat'].astype(str).str.strip()

    # Apply normalisation map
    df['attack_cat'] = df['attack_cat'].apply(
        lambda x: CAT_MAP.get(x, x))

    # Drop rows where attack_cat is None (normal/benign traffic)
    # and rows with NaN features
    df = df[df['attack_cat'].notna()]
    df.replace([float('inf'), float('-inf')], float('nan'),
               inplace=True)
    df.dropna(inplace=True)

    label_counts = df['attack_cat'].value_counts()
    print(f"  Attack rows: {len(df)} | "
          f"Categories: {len(label_counts)}")
    print(f"  Distribution (top 5): "
          f"{dict(label_counts.head(5))}")

    if len(label_counts) == 0:
        print(f"  No valid categories — skipping")
        continue

    # Stratified sample per category
    per_class = max(10, SAMPLES_PER_FILE // len(label_counts))
    sampled_parts = []
    for label in label_counts.index:
        subset = df[df['attack_cat'] == label]
        n_take = min(per_class, len(subset))
        if n_take > 0:
            sampled_parts.append(
                subset.sample(n=n_take,
                              random_state=42 + file_i))

    if not sampled_parts:
        print(f"  No samples — skipping")
        continue

    file_sampled = pd.concat(
        sampled_parts, ignore_index=True
    ).sample(frac=1, random_state=42+file_i).reset_index(drop=True)

    print(f"  Sampled: {len(file_sampled)} rows | "
          f"{file_sampled['attack_cat'].nunique()} classes")
    print(f"  Classes: "
          f"{list(file_sampled['attack_cat'].value_counts().index)}")

    unsw_seg_dfs.append(file_sampled)
    unsw_seg_idxs.append(
        np.full(len(file_sampled), file_i-1, dtype=np.int32))

if not unsw_seg_dfs:
    print("ERROR: No segments loaded")
    exit(1)

# Concatenate IN ORDER — File 1 first, File 4 last
unsw_ordered = pd.concat(unsw_seg_dfs, ignore_index=True)
file_index   = np.concatenate(unsw_seg_idxs)

print(f"\nTotal UNSW rows (ordered): {len(unsw_ordered)}")
print(f"Segment distribution: "
      f"{dict(zip(*np.unique(file_index, return_counts=True)))}")

# Features — drop label columns
X_unsw_raw = unsw_ordered.drop(
    columns=['attack_cat', 'label', 'Label'],
    errors='ignore'
).select_dtypes(include=[np.number])

le_unsw = LabelEncoder()
y_unsw  = le_unsw.fit_transform(unsw_ordered['attack_cat'])

print(f"\nFeature shape: {X_unsw_raw.shape}")
print(f"Classes ({len(le_unsw.classes_)}): "
      f"{list(le_unsw.classes_)}")

scaler_unsw   = StandardScaler()
X_unsw_scaled = scaler_unsw.fit_transform(X_unsw_raw)

# Verify real drift between segments
print("\nVerifying drift between UNSW segments:")
unique_segs = np.unique(file_index)
for i in range(len(unique_segs) - 1):
    mask_a = file_index == unique_segs[i]
    mask_b = file_index == unique_segs[i+1]
    rng    = np.random.default_rng(0)
    feats  = rng.choice(X_unsw_scaled.shape[1],
                        size=min(15, X_unsw_scaled.shape[1]),
                        replace=False)
    deltas = []
    for f in feats:
        stat, _ = ks_2samp(X_unsw_scaled[mask_a, f],
                            X_unsw_scaled[mask_b, f])
        deltas.append(stat)
    mean_delta = np.mean(deltas)
    flag = '✅ REAL DRIFT' if mean_delta > 0.10 else '⚠ LOW DRIFT'
    print(f"  File {i+1} → {i+2}: "
          f"KS delta = {mean_delta:.4f}  {flag}")

# Save
np.save(os.path.join(OUT_DIR, 'unsw_X.npy'), X_unsw_scaled)
np.save(os.path.join(OUT_DIR, 'unsw_y.npy'), y_unsw)
np.save(os.path.join(OUT_DIR, 'unsw_files.npy'), file_index)

print(f"\n✅ UNSW-NB15 saved:")
print(f"   unsw_X.npy     shape={X_unsw_scaled.shape}")
print(f"   unsw_y.npy     shape={y_unsw.shape}")
print(f"   unsw_files.npy shape={file_index.shape}")
print("\n✅ REBUILD COMPLETE — all 4 files, temporal order preserved")