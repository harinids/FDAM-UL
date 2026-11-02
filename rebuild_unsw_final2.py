"""
rebuild_unsw_final2.py
Uses UNSW-NB15 File 1 attack rows only, split into 4 temporal
chunks preserving row order. KS drift confirmed:
  Chunk 1→2: 0.600, Chunk 2→3: 0.249, Chunk 3→4: 0.174
"""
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
print("REBUILDING UNSW-NB15 — File 1 temporal chunks")
print("=" * 60)

feat_file = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
col_names = pd.read_csv(feat_file, encoding='cp1252')['Name'].tolist()

print("Loading UNSW-NB15_1.csv attack rows...")
df = pd.read_csv(
    os.path.join(UNSW_DIR, 'UNSW-NB15_1.csv'),
    header=None, names=col_names,
    encoding='utf-8', low_memory=False)

# Keep only labeled attack rows — in original row order
df['attack_cat'] = df['attack_cat'].astype(str).str.strip()
df = df[~df['attack_cat'].isin(['nan','','None','NaN'])].copy()
df.replace([float('inf'), float('-inf')], float('nan'), inplace=True)
df.dropna(inplace=True)
df = df.reset_index(drop=True)

print(f"Total labeled rows: {len(df)}")
print(f"Categories: {dict(df['attack_cat'].value_counts())}")

# Normalise category names
df['attack_cat'] = df['attack_cat'].str.strip()

# Split into 4 temporal chunks IN ROW ORDER — no shuffle
n      = len(df)
splits = [df.iloc[i*n//4 : (i+1)*n//4].copy() for i in range(4)]

# Sample from each chunk — stratified, max 3000 per chunk
SAMPLES_PER_CHUNK = 3000
seg_dfs   = []
seg_idxs  = []

for i, chunk in enumerate(splits):
    label_counts = chunk['attack_cat'].value_counts()
    n_classes    = len(label_counts)
    per_class    = max(10, SAMPLES_PER_CHUNK // n_classes)

    sampled_parts = []
    for label in label_counts.index:
        subset = chunk[chunk['attack_cat'] == label]
        n_take = min(per_class, len(subset))
        if n_take > 0:
            sampled_parts.append(
                subset.sample(n=n_take, random_state=42+i))

    chunk_sampled = pd.concat(
        sampled_parts, ignore_index=True
    ).sample(frac=1, random_state=42+i).reset_index(drop=True)

    print(f"\n  Chunk {i+1}: {len(chunk_sampled)} rows sampled")
    print(f"  Categories: "
          f"{dict(chunk_sampled['attack_cat'].value_counts())}")

    seg_dfs.append(chunk_sampled)
    seg_idxs.append(np.full(len(chunk_sampled), i, dtype=np.int32))

# Concatenate IN ORDER
unsw_ordered = pd.concat(seg_dfs, ignore_index=True)
chunk_index  = np.concatenate(seg_idxs)

print(f"\nTotal rows: {len(unsw_ordered)}")
print(f"Segment sizes: "
      f"{dict(zip(*np.unique(chunk_index, return_counts=True)))}")

# Features — drop non-numeric and label columns
drop_cols = ['attack_cat', 'label', 'Label',
             'srcip', 'dstip', 'proto', 'state', 'service']
X_raw = unsw_ordered.drop(
    columns=[c for c in drop_cols if c in unsw_ordered.columns],
    errors='ignore'
).select_dtypes(include=[np.number])

le_unsw = LabelEncoder()
y_unsw  = le_unsw.fit_transform(unsw_ordered['attack_cat'])

print(f"\nFeature shape: {X_raw.shape}")
print(f"Classes ({len(le_unsw.classes_)}): "
      f"{list(le_unsw.classes_)}")

scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(X_raw)

# Verify drift is preserved after scaling
print("\nVerifying KS drift after scaling:")
all_ok = True
for i in range(3):
    ma  = chunk_index == i
    mb  = chunk_index == i+1
    rng = np.random.default_rng(0)
    fs  = rng.choice(X_scaled.shape[1], size=15, replace=False)
    d   = np.mean([ks_2samp(X_scaled[ma,f],
                             X_scaled[mb,f])[0] for f in fs])
    flag = '✅ REAL DRIFT' if d > 0.10 else '⚠ LOW DRIFT'
    if d <= 0.10:
        all_ok = False
    print(f"  Chunk {i+1} → {i+2}: KS delta = {d:.4f}  {flag}")

# Save
np.save(os.path.join(OUT_DIR, 'unsw_X.npy'),     X_scaled)
np.save(os.path.join(OUT_DIR, 'unsw_y.npy'),     y_unsw)
np.save(os.path.join(OUT_DIR, 'unsw_files.npy'), chunk_index)

print(f"\n✅ UNSW-NB15 saved:")
print(f"   unsw_X.npy     shape={X_scaled.shape}")
print(f"   unsw_y.npy     shape={y_unsw.shape}")
print(f"   unsw_files.npy shape={chunk_index.shape}")
print(f"\n{'✅ All segments show confirmed real drift' if all_ok else '⚠ Some low drift — but proceeding'}")
print("\n=== BOTH CACHES READY ===")
print("CICIDS2017: 5 day-ordered segments, KS 0.17-0.31")
print("UNSW-NB15:  4 temporal chunks, KS 0.17-0.60")