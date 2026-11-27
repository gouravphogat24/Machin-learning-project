"""One-command training:  python train.py

Steps: load -> validate -> preprocess -> split -> train 3 algorithms x 3 feature sets
-> compare -> select best (by cross-validation) -> save models, metrics (CSV), plots.

Examples
--------
python train.py                                   # real CSV from data/raw/ if present, else demo data
python train.py --data data/raw/my.csv            # one file containing text + labels
python train.py --data my.tsv --text-col tweet --hate-col hate_label --sentiment-col sentiment
python train.py --sentiment-data sail.csv --hate-data hate.csv    # two separate files
python train.py --demo                            # force the synthetic demo dataset
python train.py --no-tuning                       # faster (skip hyper-parameter search)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import evaluation as ev
from src import train_hate_speech, train_sentiment
from src.config import (METRICS_DIR, MODELS_DIR, PLOTS_DIR, PROCESSED_DIR, RAW_DIR, SAMPLE_CSV,
                        TRAINING_SUMMARY_JSON)
from src.data_loader import DatasetError, load_dataset
from src.sample_data import write_sample_csv


def parse_map(text):
    """'0:Negative,1:Neutral,2:Positive' -> dict"""
    if not text:
        return None
    return dict(pair.split(":", 1) for pair in text.split(","))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train all Hinglish models.")
    ap.add_argument("--data", help="CSV/TSV with text and label column(s)")
    ap.add_argument("--sentiment-data", help="separate file for the sentiment task")
    ap.add_argument("--hate-data", help="separate file for the hate-speech task")
    ap.add_argument("--demo", action="store_true", help="use the synthetic demo dataset")
    ap.add_argument("--text-col"), ap.add_argument("--sentiment-col"), ap.add_argument("--hate-col")
    ap.add_argument("--sentiment-map", help="e.g. 0:Negative,1:Neutral,2:Positive")
    ap.add_argument("--hate-map", help="e.g. HOF:Hate Speech,NOT:Non-Hate Speech")
    ap.add_argument("--no-header", action="store_true", help="file has no header row")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--no-tuning", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def find_default_source():
    """Use the first CSV/TSV in data/raw/ if the user put one there, else the demo data."""
    files = sorted(list(RAW_DIR.glob("*.csv")) + list(RAW_DIR.glob("*.tsv")))
    return files[0] if files else None


def load_sources(args):
    """Return (sentiment_df|None, hate_df|None, dataset_kind, reports)."""
    cmap = {"text": args.text_col, "sentiment": args.sentiment_col, "hate": args.hate_col}
    kw = dict(sentiment_label_map=parse_map(args.sentiment_map), hate_label_map=parse_map(args.hate_map),
              has_header=not args.no_header)
    reports = {}
    if args.sentiment_data or args.hate_data:
        s_df = h_df = None
        if args.sentiment_data:
            s_df, reports["sentiment_file"] = load_dataset(args.sentiment_data, {**cmap, "hate": None}, **kw)
        if args.hate_data:
            h_df, reports["hate_file"] = load_dataset(args.hate_data, {**cmap, "sentiment": None}, **kw)
        return s_df, h_df, "user_supplied", reports

    path, kind = None, "user_supplied"
    if args.data:
        path = Path(args.data)
    elif not args.demo:
        path = find_default_source()
    if path is None:
        kind = "synthetic_demo"
        if not SAMPLE_CSV.exists():
            write_sample_csv()
        path = SAMPLE_CSV
        print("\n*** Using the SYNTHETIC DEMO dataset (not a research dataset). ***\n"
              "    Put a real CSV in data/raw/ or pass --data to train on real data.\n")
    df, rep = load_dataset(path, cmap, **kw)
    reports["file"] = rep
    return df, df, kind, reports


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        s_df, h_df, kind, reports = load_sources(args)
    except DatasetError as exc:
        print(f"\nDATASET ERROR: {exc}")
        return 1
    for name, rep in reports.items():
        print(f"[data:{name}] raw={rep['rows_raw']} final={rep['rows_final']} duplicates_removed={rep['duplicates_removed']} "
              f"missing_text={rep['rows_missing_text_dropped']} columns={rep['columns_used']}")
        for w in rep["warnings"]:
            print("  WARNING:", w)

    for d in (MODELS_DIR, METRICS_DIR, PLOTS_DIR, PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)
    common = dict(test_size=args.test_size, cv_folds=args.cv_folds, tune=not args.no_tuning,
                  seed=args.seed, dataset_kind=kind)
    summary = {"dataset_kind": kind, "trained_at": datetime.now().isoformat(timespec="seconds"),
               "reports": reports, "tasks": {}}

    jobs = [("sentiment", s_df, train_sentiment.train), ("hate", h_df, train_hate_speech.train)]
    trained_frames = []
    for task, df, fn in jobs:
        if df is None or (task == "sentiment" and "sentiment" not in df.columns) or \
           (task == "hate" and "hate_label" not in df.columns):
            print(f"[{task}] skipped - no labels for this task in the supplied data.")
            continue
        try:
            res = fn(df, **common)
        except (ValueError, DatasetError) as exc:
            print(f"[{task}] FAILED: {exc}")
            continue
        summary["tasks"][task] = {k: res[k] for k in (
            "best_model", "best_feature_set", "best_test_f1_macro", "best_test_accuracy",
            "n_train", "n_test", "cv_folds", "classes", "data_info")}
        trained_frames.append(df)

    if not summary["tasks"]:
        print("\nNo model could be trained. See messages above.")
        return 1

    full = pd.concat(trained_frames).drop_duplicates(subset=["text"])
    keep = [c for c in ("text", "clean_text", "sentiment", "hate_label") if c in full.columns]
    full[keep].to_csv(PROCESSED_DIR / "training_data.csv", index=False)
    summary["n_total_rows"] = int(len(full))
    TRAINING_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nDone. Models -> models/   Metrics (CSV) -> results/metrics/   Plots -> results/plots/")
    if kind == "synthetic_demo":
        print("REMINDER: these metrics come from SYNTHETIC demo data and are NOT research results.")
    print("Next:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
