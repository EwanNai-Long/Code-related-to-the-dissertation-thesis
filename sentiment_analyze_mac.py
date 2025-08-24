#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
English Sentiment Analysis + Visualization (Mac-safe, esports enhanced)
- Supports custom thresholds (--pos-th/--neg-th)
- Supports loading custom dictionaries (--custom-dict)
- Re-labels near-neutral sentences using keywords (--relabel-window)
- Compatible with CSV/TSV/TXT/XLSX/Parquet; file or folder batch processing
"""

import argparse
import os
from pathlib import Path
from typing import Optional, List, Callable, Dict, Tuple

import pandas as pd
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt

# ---------- IO ----------
def read_csv_safe(p: Path) -> pd.DataFrame:
    encodings = [None, "utf-8", "utf-8-sig", "latin1"]
    for enc in encodings:
        try:
            return pd.read_csv(p, encoding=enc, on_bad_lines="skip", low_memory=False)
        except Exception:
            continue
    return pd.read_csv(p, engine="python", on_bad_lines="skip", low_memory=False)

def read_tsv_safe(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, sep="\t", on_bad_lines="skip", low_memory=False)

def read_xlsx_safe(p: Path) -> pd.DataFrame:
    return pd.read_excel(p)

def read_parquet_safe(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p)

READERS: Dict[str, Callable[[Path], pd.DataFrame]] = {
    ".csv": read_csv_safe,
    ".tsv": read_tsv_safe,
    ".txt": read_tsv_safe,
    ".xlsx": read_xlsx_safe,
    ".xls": read_xlsx_safe,
    ".parquet": read_parquet_safe,
}

def load_dataframe(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext not in READERS:
        raise ValueError(f"Unsupported file type: {ext}")
    return READERS[ext](path)

# ---------- Column Detection ----------
def detect_text_column(df: pd.DataFrame, override: Optional[str] = None) -> str:
    if override:
        if override in df.columns:
            return override
        lowmap = {c.lower(): c for c in df.columns}
        if override.lower() in lowmap:
            return lowmap[override.lower()]
        raise KeyError(f"Text column '{override}' not found.")
    candidates = ["弹幕内容_en", "text", "danmaku", "content", "message", "comment", "body"]
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c]):
            return c
    raise KeyError("No suitable text column found.")

def detect_time_column(df: pd.DataFrame) -> Optional[str]:
    candidates = ["timestamp", "time", "datetime", "created_at"]
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

# ---------- Custom Lexicon ----------
def load_custom_dict(dict_path: Optional[str]) -> Dict[str, float]:
    """
    词库格式支持：
    1) CSV/TSV/TXT，每行：term,score  （score>0 正面；score<0 负面）
    2) 仅一列term：默认正面 +2.0
    行首#为注释；自动忽略空行。
    """
    if not dict_path:
        return {}
    p = Path(os.path.expanduser(dict_path)).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Custom dict not found: {p}")

    # 粗读文本，自动分隔
    rows: List[Tuple[str, float]] = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # 支持 term,score 或 term \t score
            if "," in line:
                term, score = line.split(",", 1)
            elif "\t" in line:
                term, score = line.split("\t", 1)
            else:
                term, score = line, "2.0"  # 单列默认正面
            term = term.strip()
            try:
                score = float(score.strip())
            except Exception:
                score = 2.0
            if term:
                rows.append((term, score))

    # 合并到 dict（后面的覆盖前面的）
    merged: Dict[str, float] = {}
    for term, score in rows:
        merged[term] = score
    return merged

def build_keyword_sets(custom: Dict[str, float]) -> Tuple[set, set]:
    pos = {t.lower() for t, s in custom.items() if s > 0}
    neg = {t.lower() for t, s in custom.items() if s < 0}
    return pos, neg

# ---------- Sentiment ----------
def label_from_compound(compound: float, pos_th=0.05, neg_th=-0.05) -> str:
    if compound >= pos_th:
        return "positive"
    if compound <= neg_th:
        return "negative"
    return "neutral"

def score_dataframe(df: pd.DataFrame, text_col: str, analyzer: SentimentIntensityAnalyzer,
                    pos_th: float, neg_th: float,
                    relabel_window: float,
                    pos_kw: set, neg_kw: set) -> pd.DataFrame:
    texts = df[text_col].fillna("").astype(str)

    results = []
    labels = []
    for t in tqdm(texts, desc="Scoring", unit="row"):
        t_lower = t.lower()
        s = analyzer.polarity_scores(t)
        comp = s["compound"]
        lab = label_from_compound(comp, pos_th, neg_th)

        # 关键词回标：只对接近中性的样本触发
        if lab == "neutral" and abs(comp) <= relabel_window:
            # 粗暴子串匹配（电竞弹幕常见短词/缩写）
            # 若同时命中正负，按分值更大的一方（这里正负都命中就保持原判）
            hit_pos = any(k in t_lower for k in pos_kw)
            hit_neg = any(k in t_lower for k in neg_kw)
            if hit_pos and not hit_neg:
                lab = "positive"
                # 轻度推动 compound（不改变原值太多，方便可重复）
                comp = max(comp, 0.15)
                s["compound"] = comp
                s["pos"] = max(s["pos"], 0.2)
                s["neu"] = min(s["neu"], 0.7)
            elif hit_neg and not hit_pos:
                lab = "negative"
                comp = min(comp, -0.15)
                s["compound"] = comp
                s["neg"] = max(s["neg"], 0.2)
                s["neu"] = min(s["neu"], 0.7)

        results.append(s)
        labels.append(lab)

    scored = pd.DataFrame(results)
    out = df.copy()
    out[["neg", "neu", "pos", "compound"]] = scored[["neg", "neu", "pos", "compound"]].values
    out["sentiment"] = labels
    return out

# ---------- Aggregation ----------
def aggregate_per_minute(df: pd.DataFrame, time_col: str, tz: Optional[str]) -> pd.DataFrame:
    work = df.copy()
    work[time_col] = pd.to_datetime(work[time_col], errors="coerce", utc=False)
    if tz:
        try:
            if work[time_col].dt.tz is None:
                work[time_col] = work[time_col].dt.tz_localize(tz, nonexistent="shift_forward", ambiguous="NaT")
            else:
                work[time_col] = work[time_col].dt.tz_convert(tz)
        except Exception:
            pass
    work["minute"] = work[time_col].dt.floor("T")
    grp = work.groupby("minute", dropna=True)
    agg = grp.agg(
        msg_count=("sentiment", "size"),
        compound_mean=("compound", "mean"),
        pos_rate=("sentiment", lambda s: (s == "positive").mean()),
        neg_rate=("sentiment", lambda s: (s == "negative").mean()),
        neu_rate=("sentiment", lambda s: (s == "neutral").mean()),
    ).reset_index()
    agg["sentiment_volume"] = agg["msg_count"] * agg["compound_mean"].abs()
    return agg.sort_values("minute")

# ---------- Visualization ----------
def plot_pie(sentiment_counts: pd.Series, save_path: Path):
    plt.figure(figsize=(5, 5))
    plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title("Sentiment Distribution")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_hist(compound_scores: pd.Series, save_path: Path):
    plt.figure(figsize=(6, 4))
    plt.hist(compound_scores, bins=20, edgecolor='black')
    plt.title("Compound Score Distribution")
    plt.xlabel("Compound Score")
    plt.ylabel("Frequency")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_trend(agg_df: pd.DataFrame, save_path: Path):
    plt.figure(figsize=(8, 4))
    plt.plot(agg_df["minute"], agg_df["compound_mean"], marker='o')
    plt.title("Sentiment Trend Over Time")
    plt.xlabel("Minute")
    plt.ylabel("Average Compound")
    plt.grid(True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

# ---------- Process ----------
def process_file(path: Path, outdir: Path, make_agg: bool, tz: Optional[str],
                 text_override: Optional[str],
                 pos_th: float, neg_th: float,
                 relabel_window: float,
                 custom_dict_path: Optional[str]) -> List[Path]:
    df = load_dataframe(path)
    text_col = detect_text_column(df, text_override)
    time_col = detect_time_column(df)

    analyzer = SentimentIntensityAnalyzer()

    # 载入并注入自定义词典（对 VADER 原始打分有直接影响）
    custom = load_custom_dict(custom_dict_path)
    if custom:
        analyzer.lexicon.update(custom)
    pos_kw, neg_kw = build_keyword_sets(custom)

    scored_df = score_dataframe(
        df, text_col, analyzer,
        pos_th=pos_th, neg_th=neg_th,
        relabel_window=relabel_window,
        pos_kw=pos_kw, neg_kw=neg_kw
    )

    # 保存逐条
    scored_path = outdir / f"{path.stem}_scored.csv"
    scored_df.to_csv(scored_path, index=False)

    # Summary
    summary = {
        "mean_compound": scored_df["compound"].mean(),
        "median_compound": scored_df["compound"].median(),
        "std_compound": scored_df["compound"].std(),
        "positive_rate": (scored_df["sentiment"] == "positive").mean(),
        "negative_rate": (scored_df["sentiment"] == "negative").mean(),
        "neutral_rate": (scored_df["sentiment"] == "neutral").mean(),
        "total_count": len(scored_df)
    }
    summary_df = pd.DataFrame([summary])
    summary_path = outdir / f"{path.stem}_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # 可视化
    sentiment_counts = scored_df["sentiment"].value_counts()
    plot_pie(sentiment_counts, outdir / f"{path.stem}_pie.png")
    plot_hist(scored_df["compound"], outdir / f"{path.stem}_hist.png")

    if make_agg and (time_col is not None):
        agg_df = aggregate_per_minute(scored_df, time_col, tz)
        agg_path = outdir / f"{path.stem}_minute_agg.csv"
        agg_df.to_csv(agg_path, index=False)
        plot_trend(agg_df, outdir / f"{path.stem}_trend.png")

    return [scored_path, summary_path]

# ---------- Main ----------
def iter_input_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    exts = tuple(READERS.keys())
    files = [p for p in input_path.rglob("*") if p.suffix.lower() in exts]
    files.sort()
    return files

def main():
    parser = argparse.ArgumentParser(description="Sentiment Analysis + Visualization (Esports Enhanced)")
    parser.add_argument("input", help="Path to file or folder")
    parser.add_argument("-o", "--outdir", default="sentiment_out", help="Output directory")
    parser.add_argument("--no-agg", action="store_true", help="Disable time aggregation")
    parser.add_argument("--tz", default=None, help="Timezone (e.g., Asia/Shanghai)")
    parser.add_argument("--text-col", default=None, help="Explicit text column name")
    parser.add_argument("--pos-th", type=float, default=0.02, help="Positive threshold for compound (default 0.02)")
    parser.add_argument("--neg-th", type=float, default=-0.02, help="Negative threshold for compound (default -0.02)")
    parser.add_argument("--relabel-window", type=float, default=0.06,
                        help="If |compound| <= window and keywords hit, re-label neutral (default 0.06)")
    parser.add_argument("--custom-dict", default=None, help="Path to custom lexicon file (CSV/TSV/TXT)")
    args = parser.parse_args()

    in_path = Path(os.path.expanduser(args.input)).resolve()
    outdir = Path(os.path.expanduser(args.outdir)).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    files = iter_input_files(in_path)
    print(f"[INFO] Found {len(files)} file(s). Output -> {outdir}")
    for f in files:
        print(f"[RUN] {f.name}")
        process_file(
            f, outdir, make_agg=not args.no_agg, tz=args.tz,
            text_override=args.text_col,
            pos_th=args.pos_th, neg_th=args.neg_th,
            relabel_window=args.relabel_window,
            custom_dict_path=args.custom_dict
        )
    print(f"[DONE] All outputs saved in {outdir}")

if __name__ == "__main__":
    main()
