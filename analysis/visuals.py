"""
Stage 6 of the AIM-02 pipeline: Visualize (static graphs).

Reads data/features_clean.csv and saves three PNG graphs to outputs/static/.

Run from the project folder:
    py -m analysis.visuals
"""
import os

import matplotlib
matplotlib.use("Agg")                      # draw to files only (no pop-up windows)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN_CSV = os.path.join("data", "features_clean.csv")
OUT_DIR = os.path.join("outputs", "static")
SUBSET = "fan, section_00, test split"
COLORS = {"normal": "#1f77b4", "anomaly": "#d62728"}
FEATURE_LABELS = {
    "rms": "RMS (normalized amplitude)",
    "zcr": "Zero-crossing rate (crossings per sample)",
    "spectral_centroid_hz": "Spectral centroid (Hz)",
    "spectral_bandwidth_hz": "Spectral bandwidth (Hz)",
}


def load_clean(path=None):
    path = path or IN_CSV
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}. Run: py -m analysis.cleaning")
    df = pd.read_csv(path)
    need = list(FEATURE_LABELS) + ["label", "domain", "attr"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from {path}: {missing}")
    if df.empty:
        raise ValueError("The cleaned data has no rows.")
    return df


def plot_rms_histogram(df, out_dir):
    """Graph 1 - question: does the RMS level differ between normal and anomalous recordings?"""
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(df["rms"].min(), df["rms"].max(), 21)
    for lab in ["normal", "anomaly"]:
        x = df.loc[df["label"] == lab, "rms"]
        ax.hist(x, bins=bins, alpha=0.65, color=COLORS[lab], edgecolor="white",
                label=f"{lab} (n={len(x)})")
    ax.set_xlabel(FEATURE_LABELS["rms"])
    ax.set_ylabel("Number of recordings")
    ax.set_title(f"Distribution of RMS by label\n({SUBSET}, n={len(df)})", fontsize=11)
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(out_dir, "fig1_rms_histogram.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_boxplots(df, out_dir):
    """Graph 2 - question: which features differ between normal and anomalous recordings?"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, feat in zip(axes.ravel(), FEATURE_LABELS):
        data = [df.loc[df["label"] == lab, feat].to_numpy() for lab in ["normal", "anomaly"]]
        bp = ax.boxplot(data, patch_artist=True)
        for patch, lab in zip(bp["boxes"], ["normal", "anomaly"]):
            patch.set_facecolor(COLORS[lab])
            patch.set_alpha(0.6)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"normal (n={len(data[0])})", f"anomaly (n={len(data[1])})"])
        ax.set_ylabel(FEATURE_LABELS[feat], fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Acoustic features by label ({SUBSET})", fontsize=12)
    path = os.path.join(out_dir, "fig2_feature_boxplots.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cluster_scatter(df, out_dir):
    """Graph 3 - question: how are spectral centroid and bandwidth related, by domain and tag?"""
    fig, ax = plt.subplots(figsize=(8, 6))
    df = df.assign(group=df["domain"] + " / " + df["attr"])
    palette = plt.get_cmap("tab10")
    markers = {"normal": "o", "anomaly": "x"}
    for i, (g, part) in enumerate(df.groupby("group")):
        for lab in ["normal", "anomaly"]:
            sub = part[part["label"] == lab]
            if sub.empty:
                continue
            ax.scatter(sub["spectral_centroid_hz"], sub["spectral_bandwidth_hz"],
                       color=palette(i), marker=markers[lab], s=36, alpha=0.8,
                       label=f"{g}, {lab} (n={len(sub)})")
    ax.set_xlabel(FEATURE_LABELS["spectral_centroid_hz"])
    ax.set_ylabel(FEATURE_LABELS["spectral_bandwidth_hz"])
    ax.set_title(f"Spectral centroid vs bandwidth ({SUBSET})\ncolor = domain / attribute tag, marker = label",
                 fontsize=11)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    path = os.path.join(out_dir, "fig3_centroid_vs_bandwidth.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_visuals(in_csv=None, out_dir=None):
    out_dir = out_dir or OUT_DIR
    df = load_clean(in_csv)
    os.makedirs(out_dir, exist_ok=True)
    return [plot_rms_histogram(df, out_dir),
            plot_feature_boxplots(df, out_dir),
            plot_cluster_scatter(df, out_dir)]


if __name__ == "__main__":
    try:
        paths = run_visuals()
    except (FileNotFoundError, KeyError, ValueError) as e:
        print("ERROR:", e)
        raise SystemExit(1)
    print("Saved:")
    for p in paths:
        print("  ", p)
