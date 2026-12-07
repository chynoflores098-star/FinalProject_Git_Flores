"""
Runs the whole AIM-02 pipeline in order and reports what happened.

    extract features -> clean -> statistics -> static graphs -> animations

The Flask "Run Analysis" button calls run_pipeline(). It can also be run from
the terminal:  py -m analysis.pipeline
"""
import datetime
import json
import os
import time

RUN_LOG = os.path.join("outputs", "tables", "run_log.json")


def run_pipeline(reextract=True):
    """Return a dict: ok, error, notes, steps (name + seconds), total_seconds."""
    t_start = time.perf_counter()
    log = {"ok": False, "error": None, "notes": [], "steps": []}

    def step(name, fn):
        t0 = time.perf_counter()
        out = fn()
        log["steps"].append({"step": name, "seconds": round(time.perf_counter() - t0, 3)})
        return out

    try:
        # Imported here so a missing package gives a readable message, not a crash.
        from analysis import features, cleaning, stats, visuals, animations

        raw_split = os.path.join(features.RAW_DIR, features.SPLIT)
        if reextract and os.path.isdir(raw_split):
            step("extract features (audio -> CSV)", features.run_extraction)
        else:
            if not os.path.isfile(features.OUT_CSV):
                raise FileNotFoundError(
                    f"No raw audio folder ({raw_split}) and no cached {features.OUT_CSV}. "
                    "Download the dataset (see README) and run again.")
            log["notes"].append(
                "Raw audio folder not found (or re-extraction skipped): "
                f"the cached {features.OUT_CSV} was reused.")
        step("clean data", cleaning.run_cleaning)
        step("statistics (NumPy)", stats.run_stats)
        step("static graphs", visuals.run_visuals)
        step("animations", animations.run_animations)
        log["ok"] = True
    except ImportError as e:
        log["error"] = f"A required Python package is missing: {e}. Run: pip install -r requirements.txt"
    except (FileNotFoundError, KeyError, ValueError) as e:
        log["error"] = str(e)
    except OSError as e:
        log["error"] = f"A file could not be read or written: {e}"

    log["total_seconds"] = round(time.perf_counter() - t_start, 3)
    log["finished_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        os.makedirs(os.path.dirname(RUN_LOG), exist_ok=True)
        with open(RUN_LOG, "w") as fh:
            json.dump(log, fh, indent=2)
    except OSError:
        pass
    return log


if __name__ == "__main__":
    result = run_pipeline()
    print("OK" if result["ok"] else "FAILED", "-", result["total_seconds"], "s")
    for s in result["steps"]:
        print(f"  {s['seconds']:>8} s  {s['step']}")
    for n in result["notes"]:
        print("NOTE:", n)
    if result["error"]:
        print("ERROR:", result["error"])
