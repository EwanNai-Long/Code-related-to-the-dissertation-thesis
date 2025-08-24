# batch_translate_danmaku.py
import argparse, json, os, sys, time
from random import uniform
from pathlib import Path
from typing import List, Dict
import pandas as pd

# Optional progress bar
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

CANDIDATE_TEXT_COLS = [
    "Danmaku Content","Content","Danmaku","Text","Comment",
    "message","Message","text","Text","content","Content",
    "danmaku","comment"
]

def find_text_col(df: pd.DataFrame, prefer: str|None) -> str:
    if prefer and prefer in df.columns:
        return prefer
    for c in CANDIDATE_TEXT_COLS:
        if c in df.columns:
            return c
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    return obj_cols[0] if obj_cols else df.columns[0]

def load_cache(path: Path) -> Dict[str,str]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_cache(path: Path, cache: Dict[str,str]):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def google_translate(texts: List[str]) -> List[str]:
    """Safe line-by-line translation with retries and backoff"""
    from deep_translator import GoogleTranslator
    tr = GoogleTranslator(source="auto", target="en")
    out = []
    for t in texts:
        ok = False
        for attempt in range(4):
            try:
                out.append(tr.translate(t))
                ok = True
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if not ok:
            out.append("")
        time.sleep(uniform(0.05, 0.15))
    return out

def deepl_translate(texts: List[str]) -> List[str]:
    """DeepL batch translation (requires DEEPL_API_KEY)"""
    import deepl
    key = os.getenv("DEEPL_API_KEY")
    if not key:
        raise RuntimeError("DEEPL_API_KEY not set. Please run `export DEEPL_API_KEY=your_key` first.")
    tr = deepl.Translator(key)
    out = []
    B = 50
    for i in range(0, len(texts), B):
        chunk = texts[i:i+B]
        ok = False
        for attempt in range(3):
            try:
                res = tr.translate_text(chunk, target_lang="EN", preserve_formatting=True)
                out.extend([r.text for r in res])
                ok = True
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if not ok:
            out.extend([""] * len(chunk))
        time.sleep(0.3)
    return out

def translate_unique(values: List[str], backend: str) -> List[str]:
    if backend == "google":
        return google_translate(values)
    elif backend == "deepl":
        return deepl_translate(values)
    else:
        raise RuntimeError(f"Unsupported backend: {backend}")

def add_vader_scores(df: pd.DataFrame, col_en: str):
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except Exception as e:
        print(f"VADER not installed (skipped): {e}")
        return
    sid = SentimentIntensityAnalyzer()
    scores = df[col_en].fillna("").astype(str).map(lambda x: sid.polarity_scores(x)["compound"])
    df[col_en + "_vader"] = scores

def process_file(in_file: Path, out_dir: Path, text_col_arg: str|None, backend: str,
                 cache: Dict[str,str], cache_path: Path, col_en_name: str, with_vader: bool) -> tuple[int,int,Path]:
    try:
        df = pd.read_excel(in_file, engine="openpyxl")
    except Exception as e:
        raise RuntimeError(f"Failed to read: {in_file.name} -> {e}")

    text_col = find_text_col(df, text_col_arg)
    s = df[text_col].fillna("").astype(str).str.strip()

    # Deduplicate texts
    unique = sorted({x for x in s if x})
    to_translate = [u for u in unique if u not in cache]

    if to_translate:
        pbar = tqdm(total=len(to_translate), desc=f"Translating {in_file.name}")
        for idx, src in enumerate(to_translate, 1):
            tgt = translate_unique([src], backend=backend)[0]
            cache[src] = tgt if tgt is not None else ""
            if idx % 200 == 0:
                save_cache(cache_path, cache)
            pbar.update(1)
        save_cache(cache_path, cache)

    df[col_en_name] = s.map(lambda x: cache.get(x, ""))

    if with_vader:
        add_vader_scores(df, col_en_name)

    out_path = out_dir / f"{in_file.stem}_en.xlsx"
    try:
        df.to_excel(out_path, index=False)
    except Exception as e:
        raise RuntimeError(f"Failed to write: {out_path.name} -> {e}")

    return len(df), len(df), out_path

def main():
    ap = argparse.ArgumentParser(description="Batch translate danmaku into English, with optional VADER sentiment scores (safe line-by-line, with caching)")
    ap.add_argument("--in-dir", help="Input directory (or use --in-file)")
    ap.add_argument("--in-file", help="Input single Excel file")
    ap.add_argument("--pattern", default="*.xlsx", help="File pattern (for --in-dir), default *.xlsx")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--text-col", default="Danmaku Content", help="Text column name, default: Danmaku Content (leave empty for auto-detection)")
    ap.add_argument("--backend", choices=["google","deepl"], default="google", help="Translation backend, default google")
    ap.add_argument("--cache", default="translate_cache.json", help="Cache file path, default translate_cache.json")
    ap.add_argument("--col-en", default="danmaku_en", help="English column name, default danmaku_en")
    ap.add_argument("--with-vader", action="store_true", help="Also compute VADER sentiment scores")
    args = ap.parse_args()

    in_dir = Path(args.in_dir).expanduser().resolve() if args.in_dir else None
    in_file = Path(args.in_file).expanduser().resolve() if args.in_file else None
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = Path(args.cache).expanduser().resolve()
    cache = load_cache(cache_path)

    files = []
    if in_file and in_file.is_file():
        files = [in_file]
    elif in_dir and in_dir.is_dir():
        files = sorted(in_dir.glob(args.pattern))
        if not files:
            sys.exit(f"No matching files found: {args.pattern}")
    else:
        sys.exit("Please provide a valid --in-file or --in-dir")

    total_files = len(files)
    print(f"Found {total_files} files, start processing...\n")

    for i, f in enumerate(files, 1):
        try:
            _, _, out_path = process_file(
                f, out_dir, args.text_col if args.text_col.strip() else None,
                args.backend, cache, cache_path, args.col_en, args.with_vader
            )
            print(f"[{i}/{total_files}] ✅ {f.name} -> {out_path.name}")
        except Exception as e:
            print(f"[{i}/{total_files}] ❌ {f.name} -> {e}")

    save_cache(cache_path, cache)
    print("\nDone. Cache written to:", cache_path)

if __name__ == "__main__":
    main()
