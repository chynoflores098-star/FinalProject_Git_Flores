"""
Stage 1-3 of the AIM-02 pipeline: Load, Standardize, Filter.

Reads MIMII DG fan recordings (.wav), applies the approved filter, and
converts each recording into ONE row of acoustic features using NumPy.

Run from the project folder:
    py -m analysis.features
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.io import wavfile

# ---------------------------------------------------------------------------
# SETTINGS - change these if your instructor changes your filter
# ---------------------------------------------------------------------------
RAW_DIR = os.path.join(os.path.expanduser("~"), "Documents", "mimii_raw", "fan", "fan")
SPLIT = "test"                 # approved filter: test split only
SECTIONS = ["section_00"]      # approved filter: section_00 only
DOMAINS = ["source", "target"] # approved filter: both domains

OUT_CSV = os.path.join("data", "features_raw.csv")
OUT_LOG = os.path.join("outputs", "tables", "extraction_log.json")

# File name pattern, e.g. section_00_source_test_anomaly_0000_m-n_W.wav
NAME_RE = re.compile(
    r"^(?P<section>section_\d+)_(?P<domain>source|target)_(?P<split>train|test)_"
    r"(?P<label>normal|anomaly)_(?P<file_no>\d+)_(?P<attr>.+)\.wav$"
)


def parse_filename(name):
    """Return a dict of metadata from the file name, or None if it does not match."""
    m = NAME_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["file_no"] = int(d["file_no"])
    d["file_name"] = name
    return d


def to_float_mono(samples):
    """Convert raw samples to float in [-1, 1] (normalized amplitude) and one channel."""
    x = np.asarray(samples)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / float(np.iinfo(x.dtype).max + 1)
    else:
        x = x.astype(np.float64)
    if x.ndim == 2:            # several channels -> average them
        x = x.mean(axis=1)
    return x


def extract_features(x, sr):
    """Compute acoustic features with NumPy. Raises ValueError on unusable audio."""
    if x.size < 2:
        raise ValueError("too few samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite samples")

    rms = float(np.sqrt(np.mean(x ** 2)))                           # normalized amplitude
    peak = float(np.max(np.abs(x)))                                  # normalized amplitude
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))            # crossings per sample

    mag = np.abs(np.fft.rfft(x))                                     # magnitude spectrum
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)                      # Hz
    total = mag.sum()
    if total <= 0:
        raise ValueError("silent recording (zero spectrum)")
    centroid = float((freqs * mag).sum() / total)                    # Hz
    bandwidth = float(np.sqrt(((freqs - centroid) ** 2 * mag).sum() / total))  # Hz

    return {
        "rms": rms,
        "peak": peak,
        "zcr": zcr,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
    }


def run_extraction(raw_dir=None, out_csv=None, out_log=None):
    raw_dir = raw_dir or RAW_DIR
    out_csv = out_csv or OUT_CSV
    out_log = out_log or OUT_LOG
    t0 = time.perf_counter()

    # ---- Stage 1: LOAD - verify the folder exists ----
    split_dir = os.path.join(raw_dir, SPLIT)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Folder not found: {split_dir}")
    all_files = sorted(f for f in os.listdir(split_dir) if f.lower().endswith(".wav"))

    log = {
        "raw_folder": split_dir,
        "filter": {"split": SPLIT, "sections": SECTIONS, "domains": DOMAINS},
        "wav_files_in_folder": len(all_files),
        "name_not_recognized": [],
        "excluded_by_filter": 0,
        "read_failures": [],
        "feature_failures": [],
    }

    # ---- Stage 3: FILTER (applied on file names, before any audio is read) ----
    selected = []
    for f in all_files:
        meta = parse_filename(f)
        if meta is None:
            log["name_not_recognized"].append(f)
            continue
        if (meta["split"] == SPLIT and meta["section"] in SECTIONS
                and meta["domain"] in DOMAINS):
            selected.append(meta)
        else:
            log["excluded_by_filter"] += 1
    log["files_after_filter"] = len(selected)

    if not selected:
        raise ValueError("The filter kept 0 files. Check SPLIT, SECTIONS and DOMAINS.")

    # ---- Stage 2: STANDARDIZE - read audio, convert, extract features ----
    rows = []
    for meta in selected:
        path = os.path.join(split_dir, meta["file_name"])
        try:
            sr, samples = wavfile.read(path)
        except Exception as e:                     # unreadable / corrupted file
            log["read_failures"].append({"file": meta["file_name"], "error": str(e)})
            continue
        try:
            x = to_float_mono(samples)
            feats = extract_features(x, sr)
        except ValueError as e:                    # unusable audio: record, never use 0
            log["feature_failures"].append({"file": meta["file_name"], "error": str(e)})
            continue
        rows.append({
            **meta,
            "sampling_rate_hz": int(sr),
            "n_samples": int(x.size),
            "duration_s": x.size / sr,
            **feats,
        })

    df = pd.DataFrame(rows)
    log["rows_written"] = len(df)
    log["extraction_seconds"] = round(time.perf_counter() - t0, 2)

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(out_log), exist_ok=True)
    df.to_csv(out_csv, index=False)
    with open(out_log, "w") as fh:
        json.dump(log, fh, indent=2)
    return df, log


if __name__ == "__main__":
    try:
        df, log = run_extraction()
    except (FileNotFoundError, ValueError) as e:
        print("ERROR:", e)
        raise SystemExit(1)
    print(f"WAV files in folder : {log['wav_files_in_folder']}")
    print(f"Excluded by filter  : {log['excluded_by_filter']}")
    print(f"Kept by filter      : {log['files_after_filter']}")
    print(f"Read failures       : {len(log['read_failures'])}")
    print(f"Feature failures    : {len(log['feature_failures'])}")
    print(f"Rows written        : {log['rows_written']}  ->  {OUT_CSV}")
    print(f"Time                : {log['extraction_seconds']} s")
    print()
    print(df.groupby(["label", "domain"]).size())
    print()
    print(df[["rms", "zcr", "spectral_centroid_hz", "spectral_bandwidth_hz"]].describe().round(4))
