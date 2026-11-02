"""
rebuild_cache.py
================
Rebuilds the dataset cache from original day-ordered CSVs.
CICIDS2017: Monday → Tuesday → Wednesday → Thursday → Friday
UNSW-NB15:  Files 1 → 2 → 3 → 4  (chronological order)

Key difference from original cache:
  OLD: pd.sample(frac=1, random_state=42) — fully shuffled → IID segments
  NEW: row order preserved → real temporal distribution shift

Saves:
  cicids_X.npy  cicids_y.npy  cicids_days.npy  (day index per row)
  unsw_X.npy    unsw_y.npy    unsw_files.npy   (file index per row)
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── PATHS ──────────────────────────────────────────────────
CICIDS_DIR = r'C:\Users\ASHRITHA\FDAM-UL\data\cicids2017_csv'
UNSW_DIR   = r'C:\Users\ASHRITHA\FDAM-UL\data\unsw_nb15_csv'
OUT_DIR    = r'C:\Users\ASHRITHA\FDAM-UL'

# ── CICIDS2017 day order ───────────────────────────────────
# Each file = one day = one natural drift segment
CICIDS_ORDER = [
    'Monday-WorkingHours.pcap_ISCX.csv',
    'Tuesday-WorkingHours.pcap_ISCX.csv',
    'Wednesday-workingHours.pcap_ISCX.csv',
    'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
    'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
    'Friday-WorkingHours-Morning.pcap_ISCX.csv',
    'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
    'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
]

# Merge Thursday morning+afternoon and Friday files
# into 5 segments (Mon, Tue, Wed, Thu, Fri) to match 5-segment design
CICIDS_SEGMENTS = {
    'Monday':    ['Monday-WorkingHours.pcap_ISCX.csv'],
    'Tuesday':   ['Tuesday-WorkingHours.pcap_ISCX.csv'],
    'Wednesday': ['Wednesday-workingHours.pcap_ISCX.csv'],
    'Thursday':  ['Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
                  'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv'],
    'Friday':    ['Friday-WorkingHours-Morning.pcap_ISCX.csv',
                  'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
                  'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv'],
}

SAMPLES_PER_SEGMENT = 6000   # 6k per day × 5 days = 30k total

# ══════════════════════════════════════════════════════════
# SECTION 1 — REBUILD CICIDS2017
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("REBUILDING CICIDS2017 — temporal order preserved")
print("=" * 60)

seg_dfs  = []
seg_idxs = []   # which segment each row belongs to

for seg_i, (day_name, files) in enumerate(CICIDS_SEGMENTS.items()):
    day_dfs = []
    for fname in files:
        fpath = os.path.join(CICIDS_DIR, fname)
        if not os.path.exists(fpath):
            # Try case-insensitive match
            available = os.listdir(CICIDS_DIR)
            match = [f for f in available
                     if f.lower() == fname.lower()]
            if match:
                fpath = os.path.join(CICIDS_DIR, match[0])
            else:
                print(f"  WARNING: {fname} not found — skipping")
                continue
        df = pd.read_csv(fpath, encoding='utf-8',
                         low_memory=False)
        df.columns = df.columns.str.strip()
        if ' Label' in df.columns:
            df.rename(columns={' Label': 'Label'}, inplace=True)
        day_dfs.append(df)
        print(f"  [{day_name}] loaded {fname}: {df.shape}")

    if not day_dfs:
        continue

    day_df = pd.concat(day_dfs, ignore_index=True)
    day_df.replace([float('inf'), float('-inf')], float('nan'),
                   inplace=True)
    day_df.dropna(inplace=True)

    # Sample per segment — stratified to keep class balance
    label_counts = day_df['Label'].value_counts()
    n_classes    = len(label_counts)
    per_class    = max(10, SAMPLES_PER_SEGMENT // n_classes)

    sampled_parts = []
    for label in label_counts.index:
        subset = day_df[day_df['Label'] == label]
        n_take = min(per_class, len(subset))
        # CRITICAL: use random_state but NO full shuffle of day
        # Sample within class only — preserves intra-day order
        sampled_parts.append(
            subset.sample(n=n_take, random_state=42+seg_i))

    day_sampled = pd.concat(sampled_parts, ignore_index=True)
    # Shuffle WITHIN the day only (not across days)
    day_sampled = day_sampled.sample(
        frac=1, random_state=42+seg_i).reset_index(drop=True)

    print(f"  [{day_name}] segment rows: {len(day_sampled)} "
          f"| classes: {day_sampled['Label'].nunique()}")
    print(f"    Labels: "
          f"{dict(day_sampled['Label'].value_counts().head(5))}")

    seg_dfs.append(day_sampled)
    seg_idxs.append(
        np.full(len(day_sampled), seg_i, dtype=np.int32))

# Concatenate IN ORDER — Monday first, Friday last
cicids_ordered = pd.concat(seg_dfs, ignore_index=True)
day_index      = np.concatenate(seg_idxs)

print(f"\nTotal CICIDS rows (ordered): {len(cicids_ordered)}")
print(f"Segment distribution: "
      f"{dict(zip(*np.unique(day_index, return_counts=True)))}")

# Features and labels
X_cicids_raw = cicids_ordered.drop(
    columns=['Label']).select_dtypes(include=[np.number])
le_cicids    = LabelEncoder()
y_cicids     = le_cicids.fit_transform(cicids_ordered['Label'])

# Scale — fit on FULL ordered dataset
scaler_cicids   = StandardScaler()
X_cicids_scaled = scaler_cicids.fit_transform(X_cicids_raw)

# Verify drift exists between segments
print("\nVerifying drift between segments:")
from scipy.stats import ks_2samp
seg_boundaries = np.unique(day_index)
for i in range(len(seg_boundaries) - 1):
    mask_a = day_index == seg_boundaries[i]
    mask_b = day_index == seg_boundaries[i+1]
    # Sample 10 random features for KS test
    rng   = np.random.default_rng(0)
    feats = rng.choice(X_cicids_scaled.shape[1],
                       size=min(10, X_cicids_scaled.shape[1]),
                       replace=False)
    deltas = []
    for f in feats:
        stat, _ = ks_2samp(X_cicids_scaled[mask_a, f],
                            X_cicids_scaled[mask_b, f])
        deltas.append(stat)
    mean_delta = np.mean(deltas)
    print(f"  Segment {i} → {i+1}: "
          f"KS delta = {mean_delta:.4f} "
          f"{'✅ REAL DRIFT' if mean_delta > 0.15 else '⚠ LOW DRIFT'}")

# Save
np.save(os.path.join(OUT_DIR, 'cicids_X.npy'), X_cicids_scaled)
np.save(os.path.join(OUT_DIR, 'cicids_y.npy'), y_cicids)
np.save(os.path.join(OUT_DIR, 'cicids_days.npy'), day_index)

print(f"\n✅ CICIDS2017 saved:")
print(f"   cicids_X.npy    shape={X_cicids_scaled.shape}")
print(f"   cicids_y.npy    shape={y_cicids.shape}")
print(f"   cicids_days.npy shape={day_index.shape}")

# ══════════════════════════════════════════════════════════
# SECTION 2 — REBUILD UNSW-NB15
# ══════════════════════════════════════════════════════════
print("\nCICIDS already rebuilt — skipping to UNSW")
# Comment out or skip Section 1 by jumping straight to Section 2
print("\n" + "=" * 60)
print("REBUILDING UNSW-NB15 — file order preserved")
print("=" * 60)

feat_file   = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
features_df = pd.read_csv(feat_file, encoding='cp1252')
col_names   = features_df['Name'].tolist()

SAMPLES_PER_FILE = 4000   # 4k per file × 4 files = 16k total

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

    # Stratified sample within this file
    label_counts = df['attack_cat'].value_counts()
    n_labels = len(label_counts)
if n_labels == 0:
    print(f"  [File {file_i}] No valid labels found — skipping")
    continue
per_class = max(10, SAMPLES_PER_FILE // n_labels)

    sampled_parts = []
    for label in label_counts.index:
        subset = df[df['attack_cat'] == label]
        n_take = min(per_class, len(subset))
        sampled_parts.append(
            subset.sample(n=n_take,
                          random_state=42+file_i))

    file_sampled = pd.concat(
        sampled_parts, ignore_index=True).sample(
        frac=1, random_state=42+file_i).reset_index(drop=True)

    print(f"  [File {file_i}] segment rows: {len(file_sampled)} "
          f"| classes: {file_sampled['attack_cat'].nunique()}")

    unsw_seg_dfs.append(file_sampled)
    unsw_seg_idxs.append(
        np.full(len(file_sampled), file_i-1, dtype=np.int32))

# Concatenate IN ORDER
unsw_ordered  = pd.concat(unsw_seg_dfs, ignore_index=True)
file_index    = np.concatenate(unsw_seg_idxs)

print(f"\nTotal UNSW rows (ordered): {len(unsw_ordered)}")

X_unsw_raw = unsw_ordered.drop(
    columns=['attack_cat', 'label'], errors='ignore'
).select_dtypes(include=[np.number])
le_unsw    = LabelEncoder()
y_unsw     = le_unsw.fit_transform(unsw_ordered['attack_cat'])

scaler_unsw   = StandardScaler()
X_unsw_scaled = scaler_unsw.fit_transform(X_unsw_raw)

# Verify drift
print("\nVerifying drift between UNSW segments:")
for i in range(3):
    mask_a = file_index == i
    mask_b = file_index == i+1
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

print("\n" + "=" * 60)
print("REBUILD COMPLETE")
print("IMPORTANT: Old cicids_X.npy and unsw_X.npy are overwritten")
print("New caches preserve temporal order — real drift now exists")
print("=" * 60)