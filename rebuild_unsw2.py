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
print("DIAGNOSING UNSW-NB15 FILES")
print("=" * 60)

feat_file   = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
features_df = pd.read_csv(feat_file, encoding='cp1252')
col_names   = features_df['Name'].tolist()
print(f"Feature columns ({len(col_names)}): {col_names[:10]} ...")
print(f"Last few columns: {col_names[-5:]}")

# Diagnose each file
for file_i in range(1, 5):
    fpath = os.path.join(UNSW_DIR, f'UNSW-NB15_{file_i}.csv')
    df    = pd.read_csv(fpath, header=None, names=col_names,
                        encoding='utf-8', low_memory=False,
                        nrows=5)
    print(f"\n[File {file_i}] first 5 rows columns sample:")
    # Show the last 5 columns which likely contain the label
    print(df.iloc[:, -5:].to_string())
    print(f"  'attack_cat' sample: {df['attack_cat'].tolist()}")
    if 'label' in df.columns:
        print(f"  'label' sample:      {df['label'].tolist()}")