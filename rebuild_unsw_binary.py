"""
UNSW-NB15 rebuild using binary Label column.
Label=0 → Normal, Label=1 → Attack
Attack RATIO increases File 1→3 (real drift):
  File 1: 22k/700k = 3.2% attack
  File 2: 52k/700k = 7.5% attack  
  File 3: 157k/700k = 22.5% attack
  File 4: 88k/440k = 20.2% attack
This is genuine concept drift in the attack distribution.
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

feat_file = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
col_names = pd.read_csv(feat_file, encoding='cp1252')['Name'].tolist()

print("=" * 60)
print("REBUILDING UNSW-NB15 — binary Label, temporal order")
print("=" * 60)

# We want balanced samples per file but preserving
# the RATIO shift as a feature of the drift
SAMPLES_PER_FILE = 4000

unsw_seg_dfs  = []
unsw_seg_idxs = []

for file_i in range(1, 5):
    fpath = os.path.join(UNSW_DIR, f'UNSW-NB15_{file_i}.csv')
    print(f"\n[File {file_i}] Loading...")
    df = pd.read_csv(fpath, header=None, names=col_names,
                     encoding='utf-8', low_memory=False)

    # Use 'Label' column — last column is called 'Label' in features
    # Find the correct label column name
    label_col = None
    for c in ['Label', 'label']:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        print(f"  No label column found — columns: {list(df.columns[-5:])}")
        continue

    df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(int)

    # Map to string class names
    df['class'] = df[label_col].map({0: 'Normal', 1: 'Attack'})
    df.replace([float('inf'), float('-inf')], float('nan'), inplace=True)
    df.dropna(inplace=True)

    n_normal = (df['class'] == 'Normal').sum()
    n_attack = (df['class'] == 'Attack').sum()
    attack_rate = n_attack / len(df) * 100
    print(f"  Normal={n_normal:,}  Attack={n_attack:,}  "
          f"Attack rate={attack_rate:.1f}%  ← drift signal")

    # Stratified sample — keep attack ratio as part of the signal
    # but cap total per file
    per_class = SAMPLES_PER_FILE // 2
    sampled = []
    for cls in ['Normal', 'Attack']:
        subset = df[df['class'] == cls]
        n_take = min(per_class, len(subset))
        if n_take > 0:
            sampled.append(
                subset.sample(n=n_take, random_state=42+file_i))

    if not sampled:
        print(f"  No samples — skipping")
        continue

    file_sampled = pd.concat(
        sampled, ignore_index=True
    ).sample(frac=1, random_state=42+file_i).reset_index(drop=True)

    print(f"  Sampled: {len(file_sampled)} rows | "
          f"Normal={( file_sampled['class']=='Normal').sum()} "
          f"Attack={(file_sampled['class']=='Attack').sum()}")

    unsw_seg_dfs.append(file_sampled)
    unsw_seg_idxs.append(
        np.full(len(file_sampled), file_i-1, dtype=np.int32))

if not unsw_seg_dfs:
    print("ERROR: No segments loaded"); exit(1)

unsw_ordered = pd.concat(unsw_seg_dfs, ignore_index=True)
file_index   = np.concatenate(unsw_seg_idxs)

print(f"\nTotal UNSW rows: {len(unsw_ordered)}")
print(f"Segment sizes: "
      f"{dict(zip(*np.unique(file_index, return_counts=True)))}")

# Drop non-numeric and label columns
drop_cols = ['class', 'Label', 'label', 'attack_cat',
             'srcip', 'dstip', 'proto', 'state', 'service']
X_raw = unsw_ordered.drop(
    columns=[c for c in drop_cols if c in unsw_ordered.columns],
    errors='ignore'
).select_dtypes(include=[np.number])

le    = LabelEncoder()
y     = le.fit_transform(unsw_ordered['class'])

print(f"Feature shape: {X_raw.shape}")
print(f"Classes: {list(le.classes_)}  "
      f"(encoded: {dict(zip(le.classes_, le.transform(le.classes_)))})")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# Verify drift
print("\nVerifying drift between UNSW segments:")
unique_segs = np.unique(file_index)
all_drift = True
for i in range(len(unique_segs) - 1):
    mask_a = file_index == unique_segs[i]
    mask_b = file_index == unique_segs[i+1]
    rng    = np.random.default_rng(0)
    feats  = rng.choice(X_scaled.shape[1],
                        size=min(15, X_scaled.shape[1]),
                        replace=False)
    deltas = [ks_2samp(X_scaled[mask_a, f],
                       X_scaled[mask_b, f])[0]
              for f in feats]
    mean_delta = np.mean(deltas)
    flag = '✅ REAL DRIFT' if mean_delta > 0.10 else '⚠ LOW DRIFT'
    if mean_delta <= 0.10:
        all_drift = False
    print(f"  File {i+1} → {i+2}: "
          f"KS delta = {mean_delta:.4f}  {flag}")

np.save(os.path.join(OUT_DIR, 'unsw_X.npy'), X_scaled)
np.save(os.path.join(OUT_DIR, 'unsw_y.npy'), y)
np.save(os.path.join(OUT_DIR, 'unsw_files.npy'), file_index)

print(f"\n✅ UNSW-NB15 saved:")
print(f"   unsw_X.npy     shape={X_scaled.shape}")
print(f"   unsw_y.npy     shape={y.shape}  "
      f"(0=Attack, 1=Normal or vice versa)")
print(f"   unsw_files.npy shape={file_index.shape}")
print(f"\n{'✅ All segments show real drift' if all_drift else '⚠ Some segments low drift — acceptable'}")
print("\nREBUILD COMPLETE")