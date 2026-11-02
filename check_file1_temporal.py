# check_file1_temporal.py - fixed
import os, numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings('ignore')

UNSW_DIR = r'C:\Users\ASHRITHA\FDAM-UL\data\unsw_nb15_csv'
feat_file = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
col_names = pd.read_csv(feat_file, encoding='cp1252')['Name'].tolist()

print("Loading File 1 attack rows only...")
df = pd.read_csv(os.path.join(UNSW_DIR, 'UNSW-NB15_1.csv'),
                 header=None, names=col_names,
                 encoding='utf-8', low_memory=False)

df['attack_cat'] = df['attack_cat'].astype(str).str.strip()
df = df[~df['attack_cat'].isin(['nan','','None','NaN'])].copy()
df.replace([float('inf'),float('-inf')], float('nan'), inplace=True)
df.dropna(inplace=True)
df = df.reset_index(drop=True)

print(f"Total labeled rows: {len(df)}")

# Split into 4 temporal chunks IN ROW ORDER
n = len(df)
splits = [df.iloc[i*n//4 : (i+1)*n//4] for i in range(4)]

print("\nChunk category distributions:")
for i, chunk in enumerate(splits):
    cats = dict(chunk['attack_cat'].value_counts().head(4))
    print(f"  Chunk {i+1} ({len(chunk)} rows): {cats}")

# KS drift between chunks
drop_cols = ['attack_cat','label','Label','srcip','dstip',
             'proto','state','service']
X_num = df.drop(columns=[c for c in drop_cols if c in df.columns],
                errors='ignore').select_dtypes(include=[np.number])
X_sc  = StandardScaler().fit_transform(X_num)

chunk_idx = np.concatenate(
    [np.full(len(splits[i]), i) for i in range(4)])

print("\nKS drift between temporal chunks:")
for i in range(3):
    ma = chunk_idx == i
    mb = chunk_idx == i+1
    rng = np.random.default_rng(0)
    fs  = rng.choice(X_sc.shape[1], size=15, replace=False)
    d   = np.mean([ks_2samp(X_sc[ma,f],
                            X_sc[mb,f])[0] for f in fs])
    flag = '✅ REAL DRIFT' if d > 0.10 else '⚠ LOW DRIFT'
    print(f"  Chunk {i+1} → {i+2}: KS delta = {d:.4f}  {flag}")