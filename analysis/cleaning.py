"""
Stage 4 of the AIM-02 pipeline: Clean.

Reads data/features_raw.csv and writes data/features_clean.csv plus a
cleaning summary. Raw data is never modified.

Run from the project folder:
    py -m analysis.cleaning
"""
import json
import os

import numpy as np
import pandas as pd

IN_CSV = os.path.join("data", "features_raw.csv")
OUT_CSV = os.path.join("data", "features_clean.csv")
OUT_SUMMARY_CSV = os.path.join("outputs", "tables", "cleaning_summary.csv")
OUT_SUMMARY_JSON = os.path.join("outputs", "tables", "cleaning_summary.json")

REQUIRED = ["file_name", "section", "domain", "label", "file_no",
            "sampling_rate_hz", "rms", "zcr",
            "spectral_centroid_hz", "spectral_bandwidth_hz"]
NUMERIC = ["file_no", "sampling_rate_hz", "rms", "peak", "zcr",
           "spectral_centroid_hz", "spectral_bandwidth_hz", "duration_s"]
FEATURES = ["rms", "zcr", "spectral_centroid_hz", "spectral_bandwidth_hz"]
LABELS = ["normal", "anomaly"]
DOMAINS = ["source", "target"]


def load_raw(path=None):
    """Stage 1: read the feature CSV and verify the required columns exist."""
    path = path or IN_CSV
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}. Run: py -m analysis.features")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise KeyError(f"Required columns missing from {path}: {missing}")
    return df


def standardize(df):
    """Stage 2: convert numeric columns; count values that fail to convert."""
    df = df.copy()
    failures = {}
    for col in NUMERIC:
        if col not in df.columns:
            continue
        before = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        failures[col] = int(df[col].isna().sum()) - before
    return df, failures


def flag_invalid(df):
    """Add an 'invalid_reason' column ('' means valid). Rules are documented below."""
    reason = pd.Series("", index=df.index, dtype=object)

    def add(mask, text):
        nonlocal reason
        reason = reason.where(~mask, reason + text + ";")

    add(~df["label"].isin(LABELS), "unknown_label")
    add(~df["domain"].isin(DOMAINS), "unknown_domain")
    add(df["rms"] <= 0, "rms<=0")
    add(~df["zcr"].between(0, 1), "zcr_outside_0_1")
    add(df["spectral_centroid_hz"] < 0, "centroid<0")
    nyquist = df["sampling_rate_hz"] / 2.0          # highest possible frequency
    add(df["spectral_centroid_hz"] > nyquist, "centroid>nyquist")
    add(df["spectral_bandwidth_hz"] < 0, "bandwidth<0")
    df = df.copy()
    df["invalid_reason"] = reason
    return df


def clean(df):
    """Stage 4: missing values, duplicates, invalid values. Returns (clean_df, summary)."""
    summary = {"rows_loaded": int(len(df))}

    # Missing values in the analysis features or key columns -> remove the row.
    # Justification: a failed feature cannot be replaced by 0 or a guess without
    # distorting the statistics, and the extraction log already records why.
    key_cols = FEATURES + ["label", "domain", "file_name"]
    missing_mask = df[key_cols].isna().any(axis=1)
    summary["missing_value_rows_removed"] = int(missing_mask.sum())
    df = df[~missing_mask]

    # Genuine duplicates: identical recording (same file name).
    dup_mask = df.duplicated(subset="file_name", keep="first")
    summary["duplicate_rows_removed"] = int(dup_mask.sum())
    df = df[~dup_mask]

    # Invalid values: flagged first, then excluded, and the reasons are kept.
    df = flag_invalid(df)
    invalid_mask = df["invalid_reason"] != ""
    summary["invalid_rows_flagged"] = int(invalid_mask.sum())
    summary["invalid_reasons"] = (
        df.loc[invalid_mask, "invalid_reason"].value_counts().to_dict()
    )
    invalid_rows = df[invalid_mask]
    df = df[~invalid_mask].drop(columns="invalid_reason")

    df = df.sort_values(["label", "domain", "file_no"]).reset_index(drop=True)
    summary["final_rows"] = int(len(df))
    summary["final_by_group"] = {
        f"{k[0]}/{k[1]}": int(v)
        for k, v in df.groupby(["label", "domain"]).size().items()
    }
    return df, invalid_rows, summary


def run_cleaning(in_csv=None, out_csv=None):
    out_csv = out_csv or OUT_CSV
    raw = load_raw(in_csv)
    std, conv_failures = standardize(raw)
    cleaned, invalid_rows, summary = clean(std)
    summary["conversion_failures"] = conv_failures
    summary["decisions"] = [
        "Raw features_raw.csv is never edited; cleaned data is a new file.",
        "Rows with missing features are removed, not filled with zeros.",
        "Duplicates are rows with the same file_name.",
        "Invalid values are flagged with a reason, then excluded.",
        "Statistical outliers are flagged later in the analysis and NOT removed.",
    ]
    if cleaned.empty:
        raise ValueError("No rows left after cleaning.")

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_SUMMARY_CSV), exist_ok=True)
    cleaned.to_csv(out_csv, index=False)
    with open(OUT_SUMMARY_JSON, "w") as fh:
        json.dump(summary, fh, indent=2)
    table = pd.DataFrame([
        ("Rows loaded", summary["rows_loaded"]),
        ("Missing-value rows removed", summary["missing_value_rows_removed"]),
        ("Duplicate rows removed", summary["duplicate_rows_removed"]),
        ("Invalid rows removed", summary["invalid_rows_flagged"]),
        ("Final rows", summary["final_rows"]),
    ], columns=["Step", "Rows"])
    table.to_csv(OUT_SUMMARY_CSV, index=False)
    return cleaned, summary


if __name__ == "__main__":
    try:
        cleaned, summary = run_cleaning()
    except (FileNotFoundError, KeyError, ValueError) as e:
        print("ERROR:", e)
        raise SystemExit(1)
    print(f"Rows loaded                 : {summary['rows_loaded']}")
    print(f"Conversion failures         : {summary['conversion_failures']}")
    print(f"Missing-value rows removed  : {summary['missing_value_rows_removed']}")
    print(f"Duplicate rows removed      : {summary['duplicate_rows_removed']}")
    print(f"Invalid rows removed        : {summary['invalid_rows_flagged']} {summary['invalid_reasons']}")
    print(f"Final rows                  : {summary['final_rows']}  ->  {OUT_CSV}")
    print()
    for group, n in summary["final_by_group"].items():
        print(f"  {group:18s} {n}")
