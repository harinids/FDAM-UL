import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

UNSW_DIR = r'C:\Users\ASHRITHA\FDAM-UL\data\unsw_nb15_csv'

feat_file   = os.path.join(UNSW_DIR, 'NUSW-NB15_features.csv')
features_df = pd.read_csv(feat_file, encoding='cp1252')
col_names   = features_df['Name'].tolist()

unsw_dfs = []
for i in range(1, 5):
    path = os.path.join(UNSW_DIR, f'UNSW-NB15_{i}.csv')
    df   = pd.read_csv(path, header=None, names=col_names,
                       encoding='utf-8', low_memory=False)
    unsw_dfs.append(df)
    print(f'Loaded UNSW-NB15_{i}.csv: {df.shape}')

unsw_full = pd.concat(unsw_dfs, ignore_index=True)
unsw_full['attack_cat'] = (unsw_full['attack_cat']
                           .astype(str).str.strip()
                           .replace({'nan': 'Normal', '': 'Normal'}))
unsw_full.replace([np.inf, -np.inf], np.nan, inplace=True)
unsw_full.dropna(inplace=True)

TARGET         = 30000
label_counts_u = unsw_full['attack_cat'].value_counts()
per_class_u    = TARGET // len(label_counts_u)

sampled_u = []
for label in label_counts_u.index:
    subset = unsw_full[unsw_full['attack_cat'] == label]
    sampled_u.append(subset.sample(
        n=min(per_class_u, len(subset)), random_state=42))

unsw_sampled  = pd.concat(sampled_u).sample(frac=1, random_state=42)
X_unsw        = unsw_sampled.drop(
    columns=['attack_cat', 'label'], errors='ignore'
).select_dtypes(include=[np.number])
le_unsw       = LabelEncoder()
y_unsw        = le_unsw.fit_transform(unsw_sampled['attack_cat'])
X_unsw_scaled = StandardScaler().fit_transform(X_unsw)

np.save('unsw_X.npy', X_unsw_scaled)
np.save('unsw_y.npy', y_unsw)

print(f'UNSW-NB15 ready: {X_unsw_scaled.shape}, '
      f'classes={len(le_unsw.classes_)}')
print('✅ unsw_X.npy and unsw_y.npy saved')