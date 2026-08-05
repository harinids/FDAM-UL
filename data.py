"""
data.py
-------
Two data sources:

1. `load_real_cicids2017(csv_dir)` — stub loader for the ACTUAL CIC-IDS2017
   CSVs once you download them from https://www.unb.ca/cic/datasets/ids-2017.html
   (no internet in this sandbox, so this path is untested here but documented).

2. `generate_synthetic_cicids2017_like(...)` — a synthetic generator that
   reproduces the *structural* property we actually need for FDAM-UL: the
   real day-by-day attack rollout of CICIDS2017:
     Monday    -> Benign only
     Tuesday   -> + FTP-Patator, SSH-Patator
     Wednesday -> + DoS GoldenEye, DoS Hulk, DoS Slowhttptest, DoS Slowloris, Heartbleed
     Thursday  -> + Web Attack (Brute Force/SQLi/XSS), Infiltration
     Friday    -> + Bot, PortScan, DDoS
   This lets the whole pipeline (drift detection -> forget set -> unlearning
   -> verification) run and be validated end-to-end right now. Swap in
   load_real_cicids2017() the moment you have the real files — every
   downstream module only depends on (X, y, day_id, class_names), so nothing
   else in the codebase needs to change.
"""
import numpy as np
import pandas as pd


DAY_ATTACKS = {
    "Monday":    ["Benign"],
    "Tuesday":   ["Benign", "FTP-Patator", "SSH-Patator"],
    "Wednesday": ["Benign", "DoS-GoldenEye", "DoS-Hulk", "DoS-Slowhttptest", "DoS-Slowloris", "Heartbleed"],
    "Thursday":  ["Benign", "WebAttack-BruteForce", "WebAttack-SQLi", "WebAttack-XSS", "Infiltration"],
    "Friday":    ["Benign", "Bot", "PortScan", "DDoS"],
}

ALL_CLASSES = sorted({c for classes in DAY_ATTACKS.values() for c in classes})
CLASS_TO_IDX = {c: i for i, c in enumerate(ALL_CLASSES)}
N_FEATURES = 30  # stand-in for a harmonized CICFlowMeter feature subset


def _class_signature(rng, class_name, n_features):
    """Each class gets a fixed latent 'signature' mean vector -> gaussian blob.
    This mimics distinct flow-statistics fingerprints per attack family."""
    seed = abs(hash(class_name)) % (2 ** 31)
    local_rng = np.random.default_rng(seed)
    return local_rng.normal(0, 1.5, n_features)


def generate_synthetic_cicids2017_like(samples_per_class_per_day=400, n_features=N_FEATURES, seed=42):
    """Returns a dict: day -> (X, y, class_names_present)."""
    rng = np.random.default_rng(seed)
    day_data = {}
    for day, classes in DAY_ATTACKS.items():
        Xs, ys = [], []
        for c in classes:
            n = samples_per_class_per_day if c != "Benign" else samples_per_class_per_day * 2
            mu = _class_signature(rng, c, n_features)
            X = rng.normal(mu, 1.0, size=(n, n_features))
            y = np.full(n, CLASS_TO_IDX[c])
            Xs.append(X)
            ys.append(y)
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        perm = rng.permutation(len(y))
        day_data[day] = (X[perm], y[perm])
    return day_data


def load_real_cicids2017(csv_dir, label_col="Label", verbose=True, max_rows_per_day=None, seed=0):
    """
    Loader for the REAL CIC-IDS2017 CSVs (MachineLearningCSV.zip contents),
    e.g. downloaded to a folder containing:
        Monday-WorkingHours.pcap_ISCX.csv
        Tuesday-WorkingHours.pcap_ISCX.csv
        Wednesday-workingHours.pcap_ISCX.csv
        Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
        Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
        Friday-WorkingHours-Morning.pcap_ISCX.csv
        Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
        Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

    Handles the known real-world quirks of this dataset:
      - column names have leading/trailing whitespace
      - "Fwd Header Length" appears twice (duplicate column bug) -> dropped
      - Inf/NaN rows (a handful of flows have divide-by-zero flow-rate fields)
      - label strings vary in punctuation/dashes across files
        ("Web Attack \u2013 Brute Force" vs "Web Attack - Brute Force" etc.)
      - Thursday and Friday are split across 2-3 files each -> merged here
        into single Thursday / Friday days, matching DAY_ATTACKS above.

    max_rows_per_day: if set (e.g. 50_000), STRATIFIED-subsamples each day
    down to at most this many rows (proportional per class, so rare classes
    like Heartbleed aren't wiped out) after cleaning/label-mapping but before
    scaling. This is a pure-numpy pipeline with no GPU -- the full dataset
    is ~2.8M rows and can be slow. Use this for a fast first real-data run
    to confirm everything works end-to-end, then set to None for the full
    dataset once you're ready for final results.

    Returns the SAME shape as generate_synthetic_cicids2017_like():
        {day_name: (X, y)} for day_name in ["Monday", ..., "Friday"],
    so nothing else in the codebase (run_pipeline.py, federated.py, etc.)
    needs to change.
    """
    import glob, os, re
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)

    files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(
            f"No CSVs found in {csv_dir}. Download CICIDS2017 from "
            "https://www.unb.ca/cic/datasets/ids-2017.html (MachineLearningCSV.zip) "
            "and point csv_dir at the extracted folder."
        )

    # ---- filename -> canonical day ----
    def file_to_day(filename):
        low = filename.lower()
        for day in DAY_ATTACKS:
            if day.lower() in low:
                return day
        return None

    # ---- robust label normalization: strip all punctuation/dashes, lowercase ----
    def normalize_label(raw):
        s = re.sub(r"[^A-Za-z0-9]+", " ", str(raw))
        s = re.sub(r"\s+", " ", s).strip().lower()
        return s

    LABEL_ALIASES = {
        "benign": "Benign",
        "ftp patator": "FTP-Patator",
        "ssh patator": "SSH-Patator",
        "dos slowloris": "DoS-Slowloris",
        "dos slowhttptest": "DoS-Slowhttptest",
        "dos hulk": "DoS-Hulk",
        "dos goldeneye": "DoS-GoldenEye",
        "heartbleed": "Heartbleed",
        "web attack brute force": "WebAttack-BruteForce",
        "web attack xss": "WebAttack-XSS",
        "web attack sql injection": "WebAttack-SQLi",
        "infiltration": "Infiltration",
        "bot": "Bot",
        "portscan": "PortScan",
        "ddos": "DDoS",
    }

    # columns that identify/leak rather than describe traffic behavior -> drop
    DROP_COLS = {"flow id", "source ip", "src ip", "destination ip", "dst ip",
                 "source port", "src port", "timestamp"}

    raw_by_day = {}   # day -> list of (X_df, y_series)
    all_feature_cols = None  # will hold the intersection across every file

    for f in files:
        day = file_to_day(os.path.basename(f))
        if day is None:
            if verbose:
                print(f"[load_real_cicids2017] skipping unrecognized file: {f}")
            continue

        # ---- memory-safe read #1: skip rows DURING parsing for large files.
        # IMPORTANT: skiprows must be a precomputed LIST of row numbers, not a
        # Python callable -- a callable forces pandas to call back into Python
        # once per row (hundreds of thousands of times for CICIDS2017's
        # larger files), which defeats the C parser's speed. A precomputed
        # list lets pandas skip those rows natively in C. ----
        if max_rows_per_day is not None:
            with open(f, "rb") as fh:
                n_lines = sum(1 for _ in fh) - 1  # minus header
            target_raw = max_rows_per_day * 6
            if n_lines > target_raw:
                keep_prob = target_raw / n_lines
                file_rng = np.random.default_rng(seed)
                rand_vals = file_rng.random(n_lines)  # vectorized, fast
                skip_rows = (np.where(rand_vals > keep_prob)[0] + 1).tolist()  # +1: header is row 0

                df = pd.read_csv(f, skiprows=skip_rows, low_memory=False)
                if verbose:
                    print(f"[load_real_cicids2017] {os.path.basename(f)}: {n_lines} rows on disk, "
                          f"streamed down to {len(df)} rows before parsing (memory-safe pre-sample)")
            else:
                df = pd.read_csv(f, low_memory=False)
        else:
            df = pd.read_csv(f, low_memory=False)

        df.columns = [c.strip() for c in df.columns]

        # drop the known duplicate "Fwd Header Length.1" bug (and any other
        # pandas-auto-suffixed duplicate columns from repeated headers)
        dup_cols = [c for c in df.columns if re.search(r"\.\d+$", c)]
        df = df.drop(columns=dup_cols, errors="ignore")

        if label_col not in df.columns:
            raise KeyError(f"Expected label column '{label_col}' not found in {f}. "
                            f"Available columns: {list(df.columns)[:10]}...")

        y_raw = df[label_col]
        df = df.drop(columns=[label_col])

        # drop identifier/leakage columns (case-insensitive match)
        drop_now = [c for c in df.columns if c.strip().lower() in DROP_COLS]
        df = df.drop(columns=drop_now, errors="ignore")

        # keep numeric columns only, clean Inf/NaN
        df = df.select_dtypes(include=[np.number])
        df = df.replace([np.inf, -np.inf], np.nan)
        valid_mask = ~df.isna().any(axis=1)

        # normalize + map labels; drop rows with unrecognized labels
        y_norm = y_raw.map(normalize_label)
        y_mapped = y_norm.map(LABEL_ALIASES)
        valid_mask = valid_mask & y_mapped.notna()

        n_dropped = (~valid_mask).sum()
        if verbose and n_dropped > 0:
            print(f"[load_real_cicids2017] {os.path.basename(f)}: dropping {n_dropped} "
                  f"rows (Inf/NaN or unrecognized label)")

        df = df.loc[valid_mask]
        y_mapped = y_mapped.loc[valid_mask]

        # ---- per-FILE cap (not just per-day): a multi-file day like Friday
        # (DDoS + PortScan + Morning) can blow past memory during pd.concat()
        # even if each individual file was small enough to skip the
        # streaming pre-sample above. Cap each file's own contribution here,
        # stratified by class, so the later concat + day-level trim never
        # has to hold more than a few multiples of max_rows_per_day at once. ----
        if max_rows_per_day is not None and len(y_mapped) > max_rows_per_day:
            keep_idx = []
            y_arr = y_mapped.values
            classes, counts = np.unique(y_arr, return_counts=True)
            for c, n_c in zip(classes, counts):
                idx_c = np.where(y_arr == c)[0]
                take = max(1, int(round(max_rows_per_day * n_c / len(y_arr))))
                take = min(take, n_c)
                keep_idx.append(rng.choice(idx_c, size=take, replace=False))
            keep_idx = np.sort(np.concatenate(keep_idx))
            df = df.iloc[keep_idx]
            y_mapped = y_mapped.iloc[keep_idx]
            if verbose:
                print(f"[load_real_cicids2017] {os.path.basename(f)}: capped this file's "
                      f"contribution to {len(y_mapped)} rows before merging with other "
                      f"files for the same day (stratified)")

        feat_cols = set(df.columns)
        all_feature_cols = feat_cols if all_feature_cols is None else (all_feature_cols & feat_cols)

        raw_by_day.setdefault(day, []).append((df, y_mapped))

    if not raw_by_day:
        raise ValueError(f"No recognized Monday..Friday files found in {csv_dir}.")

    feature_cols_sorted = sorted(all_feature_cols)
    if verbose:
        print(f"[load_real_cicids2017] using {len(feature_cols_sorted)} common numeric features "
              f"across all files")

    # merge multi-file days (Thursday, Friday) and align every day to the
    # SAME feature column set/order (this is the "Harmonization" step)
    merged = {}
    for day, parts in raw_by_day.items():
        X = pd.concat([p[0][feature_cols_sorted] for p in parts], axis=0).values.astype(float)
        y_names = pd.concat([p[1] for p in parts], axis=0).values
        y_idx = np.array([CLASS_TO_IDX[c] for c in y_names])

        if max_rows_per_day is not None and len(y_idx) > max_rows_per_day:
            # stratified subsample: proportional per class, so rare classes
            # (e.g. Heartbleed, ~11 rows in the real dataset) survive rather
            # than being wiped out by a naive random sample
            keep_idx = []
            classes, counts = np.unique(y_idx, return_counts=True)
            for c, n_c in zip(classes, counts):
                idx_c = np.where(y_idx == c)[0]
                take = max(1, int(round(max_rows_per_day * n_c / len(y_idx))))
                take = min(take, n_c)
                keep_idx.append(rng.choice(idx_c, size=take, replace=False))
            keep_idx = np.concatenate(keep_idx)
            rng.shuffle(keep_idx)
            X, y_idx = X[keep_idx], y_idx[keep_idx]
            if verbose:
                print(f"[load_real_cicids2017] {day}: subsampled to {len(y_idx)} rows "
                      f"(stratified, max_rows_per_day={max_rows_per_day})")

        merged[day] = (X, y_idx)

    # fit scaler on Monday (pure-benign baseline), apply to every day
    if "Monday" not in merged:
        raise ValueError("Monday file (benign baseline) not found -- cannot fit scaler.")
    scaler = StandardScaler().fit(merged["Monday"][0])

    day_data = {}
    for day in DAY_ATTACKS:  # preserve Mon..Fri order
        if day not in merged:
            if verbose:
                print(f"[load_real_cicids2017] WARNING: no file found for {day}, skipping")
            continue
        X, y_idx = merged[day]
        day_data[day] = (scaler.transform(X), y_idx)

    return day_data


def dirichlet_client_split(X, y, n_clients, alpha=0.5, seed=0):
    """
    Split (X, y) across n_clients ("SOC1..SOCn") with Dirichlet-controlled
    non-IID class skew. Low alpha -> highly non-IID (each SOC sees mostly
    one/two classes), high alpha -> close to IID.
    """
    rng = np.random.default_rng(seed)
    n_classes = int(y.max()) + 1
    client_idx = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        idx_c = np.where(y == c)[0]
        if len(idx_c) == 0:
            continue
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha * np.ones(n_clients))
        # convert proportions to cumulative split points
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        parts = np.split(idx_c, splits)
        for cid, part in enumerate(parts):
            client_idx[cid].extend(part.tolist())
    clients = []
    for cid in range(n_clients):
        idx = np.array(client_idx[cid], dtype=int)
        rng.shuffle(idx)
        clients.append((X[idx], y[idx]))
    return clients  # list of (X_client, y_client)
