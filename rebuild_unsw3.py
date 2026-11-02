# rebuild_unsw3.py — check label distribution
import os, numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

UNSW_DIR = r'C:\Users\ASHRITHA\FDAM-UL\data\unsw_nb15_csv'

feat_file   = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
col_names   = pd.read_csv(feat_file, encoding='cp1252')['Name'].tolist()

for file_i in range(1, 5):
    fpath = os.path.join(UNSW_DIR, f'UNSW-NB15_{file_i}.csv')
    df    = pd.read_csv(fpath, header=None, names=col_names,
                        encoding='utf-8', low_memory=False)
    df['attack_cat'] = df['attack_cat'].astype(str).str.strip()
    df['Label']      = pd.to_numeric(df['Label'], errors='coerce')

    total   = len(df)
    normal  = (df['Label'] == 0).sum()
    attack  = (df['Label'] == 1).sum()
    cats    = df[df['Label']==1]['attack_cat'].value_counts()

    print(f"\nFile {file_i}: total={total} "
          f"normal={normal} attack={attack}")
    print(f"  Attack categories: {dict(cats.head(10))}")