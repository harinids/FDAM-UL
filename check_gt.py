# check_gt.py — check the ground truth file
import os, pandas as pd
import warnings; warnings.filterwarnings('ignore')

UNSW_DIR = r'C:\Users\ASHRITHA\FDAM-UL\data\unsw_nb15_csv'

# Check if GT file exists
gt_path = os.path.join(UNSW_DIR, 'NUSW-NB15_GT.csv')
print(f"GT file exists: {os.path.exists(gt_path)}")

if os.path.exists(gt_path):
    gt = pd.read_csv(gt_path, low_memory=False)
    print(f"GT shape: {gt.shape}")
    print(f"GT columns: {list(gt.columns)}")
    print(f"GT head:\n{gt.head(3).to_string()}")
else:
    # Check what files are actually in the folder
    print("\nFiles in UNSW folder:")
    for f in os.listdir(UNSW_DIR):
        size = os.path.getsize(os.path.join(UNSW_DIR, f))
        print(f"  {f}  ({size//1024} KB)")