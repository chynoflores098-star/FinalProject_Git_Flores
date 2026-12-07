"""
Stage 5 of the AIM-02 pipeline: Analyze (NumPy statistics).

Reads data/features_clean.csv and writes tables to outputs/tables/.

Conventions (state these in the paper):
  * variance and standard deviation are SAMPLE statistics (ddof=1)
  * skewness is the moment coefficient g1 = mean(((x - mean) / sd_pop) ** 3)
  * outliers use the IQR rule (below Q1 - 1.5*IQR or above Q3 + 1.5*IQR)
    applied WITHIN each label group (normal, anomaly)
  * outliers are FLAGGED, never removed
  * Pearson r is not computed for a constant variable (reported as missing)

Run from the project folder:
    py -m analysis.stats
"""
import json
import os

import numpy as np
import pandas as pd

IN_CSV = os.path.join("data", "features_clean.csv")
OUT_DIR = os.path.join("outputs", "tables")
FEATURES = ["rms", "zcr", "spectral_centroid_hz", "spectral_bandwidth_hz"]


def describe(x):
    """Descriptive, distribution and outlier statistics for one variable."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return None                                   # insufficient data: no fake zeros
    mean = float(np.mean(x))
    median = float(np.median(x))
    std = float(np.std(x, ddof=1))
    var = float(np.var(x, ddof=1))
    q1, q3 = (float(v) for v in np.percentile(x, [25, 75]))
    iqr = q3 - q1
    sd_pop = float(np.std(x, ddof=0))
    is_constant = float(x.max()) == float(x.min())   # exact test; avoids float round-off
    skew = None if is_constant else float(np.mean(((x - mean) / sd_pop) ** 3))
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "count": n, "mean": mean, "median": median,
        "mean_minus_median": mean - median,
        "std": std, "variance": var,
        "min": float(x.min()), "max": float(x.max()),
        "range": float(x.max() - x.min()),
        "q1": q1, "q3": q3, "iqr": iqr, "skewness": skew,
        "outlier_low_fence": lo, "outlier_high_fence": hi,
        "outliers_flagged": int(((x < lo) | (x > hi)).sum()),
    }


def descriptive_table(df, features=FEATURES):
    """All-rows statistics. Outlier counts use the IQR rule WITHIN each label group."""
    rows = []
    for f in features:
        d = describe(df[f])
        if d is None:
            raise ValueError(f"Insufficient data for {f} (need at least 2 values).")
        per_label = group_stats_table(df, "label", [f])
        d["outliers_flagged"] = int(per_label["outliers_flagged"].sum())
        d.pop("outlier_low_fence")
        d.pop("outlier_high_fence")
        rows.append({"feature": f, **d})
    return pd.DataFrame(rows)


def group_stats_table(df, group_col, features=FEATURES):
    rows = []
    for g, part in df.groupby(group_col):
        for f in features:
            d = describe(part[f])
            if d is None:
                rows.append({group_col: g, "feature": f, "count": int(len(part))})
            else:
                rows.append({group_col: g, "feature": f, **d})
    return pd.DataFrame(rows)


def flag_outliers(df, features=FEATURES, group_col="label"):
    """Flag outliers with the IQR rule applied WITHIN each label group (never removed)."""
    flags = df[["file_name", "label", "domain", "file_no"]].copy()
    for f in features:
        col = pd.Series(False, index=df.index)
        for g, part in df.groupby(group_col):
            d = describe(part[f])
            if d is None:
                continue
            col.loc[part.index] = (part[f] < d["outlier_low_fence"]) | (part[f] > d["outlier_high_fence"])
        flags[f + "_outlier"] = col
    return flags


def correlation_matrix(df, method="pearson", features=FEATURES):
    """Correlation matrix. Constant variables give NaN (missing), never 0."""
    data = df[features].astype(float)
    if method == "spearman":
        data = data.rank(method="average")            # Spearman = Pearson on ranks
    out = pd.DataFrame(np.nan, index=features, columns=features)
    for a in features:
        for b in features:
            xa, xb = data[a].to_numpy(), data[b].to_numpy()
            if xa.size < 3 or np.ptp(xa) == 0 or np.ptp(xb) == 0:   # constant -> missing
                continue
            out.loc[a, b] = float(np.corrcoef(xa, xb)[0, 1])
    return out


def compare_two_groups(df, group_col, g1, g2, features=FEATURES):
    """Group comparison: sizes, means, medians, difference, Cohen's d."""
    rows = []
    for f in features:
        a = df.loc[df[group_col] == g1, f].to_numpy(dtype=float)
        b = df.loc[df[group_col] == g2, f].to_numpy(dtype=float)
        row = {"feature": f, "group_1": g1, "group_2": g2,
               "n_1": int(a.size), "n_2": int(b.size)}
        if a.size < 2 or b.size < 2:
            rows.append(row)
            continue
        sa, sb = np.var(a, ddof=1), np.var(b, ddof=1)
        pooled = np.sqrt(((a.size - 1) * sa + (b.size - 1) * sb) / (a.size + b.size - 2))
        row.update({
            "mean_1": float(a.mean()), "mean_2": float(b.mean()),
            "median_1": float(np.median(a)), "median_2": float(np.median(b)),
            "std_1": float(np.sqrt(sa)), "std_2": float(np.sqrt(sb)),
            "mean_difference_1_minus_2": float(a.mean() - b.mean()),
            "cohens_d": None if (np.ptp(a) == 0 and np.ptp(b) == 0) else float((a.mean() - b.mean()) / pooled),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def run_stats(in_csv=None, out_dir=None):
    in_csv = in_csv or IN_CSV
    out_dir = out_dir or OUT_DIR
    if not os.path.isfile(in_csv):
        raise FileNotFoundError(f"Missing {in_csv}. Run: py -m analysis.cleaning")
    df = pd.read_csv(in_csv)
    need = FEATURES + ["label", "domain", "file_name", "file_no"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from {in_csv}: {missing}")
    if len(df) < 3:
        raise ValueError("Too few rows for statistics.")

    results = {
        "descriptive": descriptive_table(df),
        "group_by_label": group_stats_table(df, "label"),
        "group_by_domain": group_stats_table(df, "domain"),
        "outlier_flags": flag_outliers(df),
        "compare_normal_vs_anomaly": compare_two_groups(df, "label", "normal", "anomaly"),
        "compare_source_vs_target": compare_two_groups(df, "domain", "source", "target"),
    }
    corr = {"pearson_all": correlation_matrix(df, "pearson"),
            "spearman_all": correlation_matrix(df, "spearman")}
    for lab in ["normal", "anomaly"]:
        corr[f"pearson_{lab}"] = correlation_matrix(df[df["label"] == lab], "pearson")

    os.makedirs(out_dir, exist_ok=True)
    for name, table in results.items():
        table.to_csv(os.path.join(out_dir, name + ".csv"), index=False)
    for name, table in corr.items():
        table.to_csv(os.path.join(out_dir, "correlation_" + name + ".csv"))
    meta = {"rows_analyzed": int(len(df)),
            "conventions": "sample variance/std (ddof=1); skewness g1; IQR outlier rule 1.5; outliers flagged not removed"}
    with open(os.path.join(out_dir, "stats_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return df, results, corr


if __name__ == "__main__":
    try:
        df, results, corr = run_stats()
    except (FileNotFoundError, KeyError, ValueError) as e:
        print("ERROR:", e)
        raise SystemExit(1)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"Rows analyzed: {len(df)}\n")
    print("DESCRIPTIVE (all rows)")
    print(results["descriptive"][["feature", "count", "mean", "median", "std", "variance", "skewness", "iqr", "outliers_flagged"]].round(4).to_string(index=False))
    print("\nNORMAL vs ANOMALY")
    print(results["compare_normal_vs_anomaly"][["feature", "n_1", "n_2", "mean_1", "mean_2", "median_1", "median_2", "cohens_d"]].round(4).to_string(index=False))
    print("\nSOURCE vs TARGET")
    print(results["compare_source_vs_target"][["feature", "n_1", "n_2", "mean_1", "mean_2", "median_1", "median_2", "cohens_d"]].round(4).to_string(index=False))
    print("\nPEARSON r (all rows)")
    print(corr["pearson_all"].round(3).to_string())
    print("\nFiles saved in", OUT_DIR)
