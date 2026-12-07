"""
Stage 6 of the AIM-02 pipeline: Visualize (two playable animations, Plotly).

Reads data/features_clean.csv and writes two self-contained HTML files to
outputs/animations/. Each has Play / Pause buttons and a slider.

  Animation 1  cumulative reveal: recordings are added in order of FILE NUMBER.
               File numbers are NOT timestamps, so this is not a time series.
  Animation 2  subgroup frames: RMS distribution of normal vs anomaly for each
               domain / attribute-tag subgroup (category frames, not time).

Run from the project folder:
    py -m analysis.animations
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go

IN_CSV = os.path.join("data", "features_clean.csv")
OUT_DIR = os.path.join("outputs", "animations")
SUBSET = "fan, section_00, test split"
COLORS = {"normal": "#1f77b4", "anomaly": "#d62728"}
LABELS = ["normal", "anomaly"]
MAX_FRAMES = 25
FRAME_MS = 700


def load_clean(path=None):
    path = path or IN_CSV
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}. Run: py -m analysis.cleaning")
    df = pd.read_csv(path)
    need = ["rms", "spectral_centroid_hz", "label", "domain", "attr", "file_no"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from {path}: {missing}")
    if len(df) < 2:
        raise ValueError("Not enough rows to animate.")
    return df


def cumulative_thresholds(df, max_frames=MAX_FRAMES):
    """File-number thresholds for the cumulative reveal (at most max_frames)."""
    levels = np.sort(df["file_no"].unique())
    if len(levels) > max_frames:
        idx = np.unique(np.linspace(0, len(levels) - 1, max_frames).round().astype(int))
        levels = levels[idx]
    return [int(v) for v in levels]


def padded_range(values, pad=0.05):
    lo, hi = float(np.min(values)), float(np.max(values))
    span = (hi - lo) or abs(hi) or 1.0
    return [lo - pad * span, hi + pad * span]


def add_controls(fig, frame_names, frame_ms=FRAME_MS):
    """Play / Pause buttons and a slider (the 'equivalent controls' your brief requires)."""
    play = {"frame": {"duration": frame_ms, "redraw": True}, "fromcurrent": True,
            "transition": {"duration": 0}}
    pause = {"frame": {"duration": 0, "redraw": False}, "mode": "immediate",
             "transition": {"duration": 0}}
    step = {"frame": {"duration": 0, "redraw": True}, "mode": "immediate",
            "transition": {"duration": 0}}
    fig.update_layout(
        updatemenus=[{
            "type": "buttons", "direction": "left", "x": 0.0, "y": -0.2,
            "xanchor": "left", "yanchor": "top",
            "buttons": [
                {"label": "Play", "method": "animate", "args": [None, play]},
                {"label": "Pause", "method": "animate", "args": [[None], pause]},
            ],
        }],
        sliders=[{
            "active": 0, "x": 0.18, "y": -0.12, "len": 0.8,
            "currentvalue": {"prefix": "Frame: "},
            "steps": [{"label": n, "method": "animate", "args": [[n], step]}
                      for n in frame_names],
        }],
        margin={"b": 150},
    )
    return fig


def build_cumulative_animation(df):
    """Animation 1: centroid vs RMS, recordings added by increasing file number."""
    xr = padded_range(df["spectral_centroid_hz"])
    yr = padded_range(df["rms"])
    thresholds = cumulative_thresholds(df)

    def traces_for(k):
        part = df[df["file_no"] <= k]
        return [go.Scatter(
            x=part.loc[part["label"] == lab, "spectral_centroid_hz"],
            y=part.loc[part["label"] == lab, "rms"],
            mode="markers", name=lab,
            marker={"color": COLORS[lab], "size": 9, "opacity": 0.75},
        ) for lab in LABELS], int(len(part))

    names, frames = [], []
    for k in thresholds:
        traces, n = traces_for(k)
        name = f"files 0-{k} (n={n})"
        names.append(name)
        frames.append(go.Frame(data=traces, name=name))

    first, _ = traces_for(thresholds[0])
    fig = go.Figure(data=first, frames=frames)
    fig.update_layout(
        title=(f"Animation 1 - cumulative reveal by file number ({SUBSET})<br>"
               "<sup>Frame variable: highest file number included. File numbers are "
               "not timestamps. Axes are fixed across frames.</sup>"),
        xaxis={"title": "Spectral centroid (Hz)", "range": xr},
        yaxis={"title": "RMS (normalized amplitude)", "range": yr},
        legend={"title": "Label"},
    )
    return add_controls(fig, names)


def subgroup_order(df):
    groups = sorted((df["domain"] + " / " + df["attr"]).unique())
    return ["all recordings"] + groups


def build_subgroup_animation(df, bins=20):
    """Animation 2: RMS histogram (normal vs anomaly) for each subgroup frame."""
    edges = np.linspace(df["rms"].min(), df["rms"].max(), bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    width = float(edges[1] - edges[0]) * 0.95
    key = df["domain"] + " / " + df["attr"]
    order = subgroup_order(df)

    def counts_for(name):
        part = df if name == "all recordings" else df[key == name]
        return {lab: np.histogram(part.loc[part["label"] == lab, "rms"], bins=edges)[0]
                for lab in LABELS}, int(len(part))

    all_counts = [counts_for(n)[0] for n in order]
    ymax = max(int(c.max()) for d in all_counts for c in d.values()) * 1.1

    def traces_for(counts):
        return [go.Bar(x=centers, y=counts[lab], width=width, name=lab,
                       marker={"color": COLORS[lab]}, opacity=0.65) for lab in LABELS]

    names, frames = [], []
    for n in order:
        counts, size = counts_for(n)
        name = f"{n} (n={size})"
        names.append(name)
        frames.append(go.Frame(data=traces_for(counts), name=name))

    fig = go.Figure(data=traces_for(all_counts[0]), frames=frames)
    fig.update_layout(
        title=(f"Animation 2 - RMS distribution by subgroup ({SUBSET})<br>"
               "<sup>Frame variable: domain / attribute-tag subgroup (categories, not time). "
               "Axes are fixed across frames.</sup>"),
        xaxis={"title": "RMS (normalized amplitude)",
               "range": [float(edges[0]), float(edges[-1])]},
        yaxis={"title": "Number of recordings", "range": [0, ymax]},
        barmode="overlay", legend={"title": "Label"},
    )
    return add_controls(fig, names)


def run_animations(in_csv=None, out_dir=None):
    out_dir = out_dir or OUT_DIR
    df = load_clean(in_csv)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fname, builder in [("anim1_cumulative_reveal.html", build_cumulative_animation),
                           ("anim2_subgroup_distribution.html", build_subgroup_animation)]:
        path = os.path.join(out_dir, fname)
        # include_plotlyjs=True embeds the library, so the file works offline
        builder(df).write_html(path, include_plotlyjs=True, full_html=True, auto_play=False)
        paths.append(path)
    return paths


if __name__ == "__main__":
    try:
        paths = run_animations()
    except (FileNotFoundError, KeyError, ValueError) as e:
        print("ERROR:", e)
        raise SystemExit(1)
    print("Saved:")
    for p in paths:
        print("  ", p)
