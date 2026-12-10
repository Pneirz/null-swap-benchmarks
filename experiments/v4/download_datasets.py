"""Download and cache Credit Default and Adult datasets under experiments/v4/data/."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

OUT_DIR = Path(__file__).resolve().parent / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_credit_default() -> dict:
    bunch = fetch_openml(data_id=42477, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    # Target column in OpenML 42477 is 'default.payment.next.month' or 'Y'
    target_col = bunch.target_names[0]
    y = pd.to_numeric(df[target_col], errors="raise").astype(int)
    feat_df = df.drop(columns=[target_col]).copy()
    for col in feat_df.columns:
        feat_df[col] = pd.to_numeric(feat_df[col], errors="raise")
    out = feat_df.copy()
    out["target"] = y
    path = OUT_DIR / "credit_default.csv.gz"
    out.to_csv(path, index=False, compression="gzip")
    return {
        "name": "default-of-credit-card-clients",
        "openml_id": 42477,
        "path": str(path),
        "rows": int(len(out)),
        "n_features": int(feat_df.shape[1]),
        "columns": list(out.columns),
        "target_col_source": target_col,
        "target_rate": float(out["target"].mean()),
        "missing_total": int(out.isna().sum().sum()),
        "sha256": sha256_file(path),
    }


def save_adult() -> dict:
    bunch = fetch_openml(data_id=1590, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    raw_rows = int(len(df))
    target_col = bunch.target_names[0]
    # Replace '?' or NaN and drop rows with missing values
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)
    y_raw = df[target_col].astype(str).str.strip()
    y = y_raw.isin([">50K", ">50K."]).astype(int)
    feat_df = df.drop(columns=[target_col]).copy()
    out = feat_df.copy()
    out["target"] = y
    path = OUT_DIR / "adult.csv.gz"
    out.to_csv(path, index=False, compression="gzip")
    return {
        "name": "adult",
        "openml_id": 1590,
        "path": str(path),
        "raw_rows": raw_rows,
        "rows": int(len(out)),
        "n_features": int(feat_df.shape[1]),
        "columns": list(out.columns),
        "dtypes": {c: str(out[c].dtype) for c in out.columns},
        "target_col_source": target_col,
        "target_rate": float(out["target"].mean()),
        "missing_total": int(out.isna().sum().sum()),
        "sha256": sha256_file(path),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "credit_default": save_credit_default(),
        "adult": save_adult(),
    }
    manifest_path = OUT_DIR / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
