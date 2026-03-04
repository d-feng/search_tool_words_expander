#!/usr/bin/env python3
"""
expand_keywords.py
==================
Read a CSV of keywords, expand each one using the rheumatology synonym
database, and write the results to an output CSV.

Usage
-----
    python expand_keywords.py input.csv
    python expand_keywords.py input.csv --out expanded.csv
    python expand_keywords.py input.csv --col "search_term"
    python expand_keywords.py input.csv --format long
    python expand_keywords.py input.csv --format wide
    python expand_keywords.py input.csv --format flat
    python expand_keywords.py input.csv --unknown keep
    python expand_keywords.py sample_keywords.csv --demo

Output formats
--------------
  long  (default)
        One row per (keyword, variant) pair.
        Columns: keyword, formal, variant, kind, variant_index

        keyword            formal                    variant                kind   variant_index
        bamboo spine       ankylosing spondylitis    ankylosing spondylitis formal 1
        bamboo spine       ankylosing spondylitis    AS                     abbr   2
        bamboo spine       ankylosing spondylitis    bamboo spine           lay    3
        ...

  wide
        One row per keyword, variants in separate columns (variant_1, variant_2, …).
        Columns: keyword, formal, total_variants, variant_1, variant_2, …

  flat
        One row per keyword, all variants joined in a single cell (pipe-separated).
        Columns: keyword, formal, matched, total_variants, variants

Input CSV
---------
  • Auto-detects the keyword column: looks for a column named
    "keyword", "term", "query", "search_term", "word", or "name"
    (case-insensitive).  If none found, uses the first column.
  • All other columns are passed through untouched.
  • Unknown keywords (not in DB) are included with formal="(unknown)"
    and variants = [original keyword].  Use --unknown drop to skip them.
"""

import csv
import sys
import argparse
from pathlib import Path

# ── Import the DB from the sibling file ──────────────────────────────────────
# search.py lives in the same folder; import it as a module.
import importlib.util, os

_HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("search", _HERE / "search.py")
_mod  = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
RheumatologyDB = _mod.RheumatologyDB


# ─────────────────────────────────────────────────────────────────────────────
# Core expand logic
# ─────────────────────────────────────────────────────────────────────────────

def _kind_label(variant: str, entry) -> str:
    if variant == entry.formal:
        return "formal"
    if variant in entry.abbreviations:
        return "abbr"
    if variant in entry.synonyms:
        return "synonym"
    if variant in entry.lay_terms:
        return "lay_term"
    return "other"


def expand_keyword(db: RheumatologyDB, keyword: str) -> dict:
    """
    Return a dict with all expansion data for one keyword.

    {
        "keyword":        str,
        "formal":         str | "(unknown)",
        "matched":        bool,
        "total_variants": int,
        "variants":       list[{"variant": str, "kind": str, "index": int}]
    }
    """
    entry    = db.get(keyword)
    variants = db.expand(keyword)   # always returns at least [keyword]

    if entry is None:
        var_rows = [{"variant": keyword, "kind": "unknown", "index": 1}]
        return {
            "keyword":        keyword,
            "formal":         "(unknown)",
            "matched":        False,
            "total_variants": 1,
            "variants":       var_rows,
        }

    var_rows = [
        {"variant": v, "kind": _kind_label(v, entry), "index": i + 1}
        for i, v in enumerate(variants)
    ]
    return {
        "keyword":        keyword,
        "formal":         entry.formal,
        "matched":        True,
        "total_variants": len(variants),
        "variants":       var_rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CSV output formats
# ─────────────────────────────────────────────────────────────────────────────

def write_long(results: list[dict], extra_cols: dict[str, list],
               out_path: Path) -> int:
    """
    One row per (keyword × variant).
    Returns total rows written.
    """
    fieldnames = (
        list(extra_cols.keys())
        + ["keyword", "formal", "matched", "variant", "kind", "variant_index"]
    )
    n = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(results):
            extra = {k: v[i] for k, v in extra_cols.items()}
            for vr in r["variants"]:
                w.writerow({
                    **extra,
                    "keyword":        r["keyword"],
                    "formal":         r["formal"],
                    "matched":        r["matched"],
                    "variant":        vr["variant"],
                    "kind":           vr["kind"],
                    "variant_index":  vr["index"],
                })
                n += 1
    return n


def write_wide(results: list[dict], extra_cols: dict[str, list],
               out_path: Path) -> int:
    """
    One row per keyword, variant_1 … variant_N columns.
    Returns rows written.
    """
    max_v = max(r["total_variants"] for r in results)
    variant_cols = [f"variant_{i+1}" for i in range(max_v)]
    fieldnames = (
        list(extra_cols.keys())
        + ["keyword", "formal", "matched", "total_variants"]
        + variant_cols
    )
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(results):
            extra = {k: v[i] for k, v in extra_cols.items()}
            row = {
                **extra,
                "keyword":        r["keyword"],
                "formal":         r["formal"],
                "matched":        r["matched"],
                "total_variants": r["total_variants"],
            }
            for j, vr in enumerate(r["variants"]):
                row[f"variant_{j+1}"] = vr["variant"]
            w.writerow(row)
    return len(results)


def write_flat(results: list[dict], extra_cols: dict[str, list],
               out_path: Path) -> int:
    """
    One row per keyword, all variants joined with ' | ' in one cell.
    Returns rows written.
    """
    fieldnames = (
        list(extra_cols.keys())
        + ["keyword", "formal", "matched", "total_variants", "variants"]
    )
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(results):
            extra = {k: v[i] for k, v in extra_cols.items()}
            w.writerow({
                **extra,
                "keyword":        r["keyword"],
                "formal":         r["formal"],
                "matched":        r["matched"],
                "total_variants": r["total_variants"],
                "variants":       " | ".join(vr["variant"] for vr in r["variants"]),
            })
    return len(results)


# ─────────────────────────────────────────────────────────────────────────────
# CSV reader
# ─────────────────────────────────────────────────────────────────────────────

_KEYWORD_COL_NAMES = {"keyword", "term", "query", "search_term", "word", "name",
                      "keywords", "terms", "queries", "words"}


def read_csv(path: Path, col: str | None) -> tuple[str, list[str], dict[str, list]]:
    """
    Returns (keyword_col_name, list_of_keywords, {other_col: [values]}).
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print(f"ERROR: {path} appears to be empty or has no header row.")
            sys.exit(1)

        # Resolve which column holds the keywords
        if col:
            if col not in reader.fieldnames:
                print(f"ERROR: Column '{col}' not found. Available: {reader.fieldnames}")
                sys.exit(1)
            kw_col = col
        else:
            # Auto-detect
            kw_col = None
            for fn in reader.fieldnames:
                if fn.lower().strip() in _KEYWORD_COL_NAMES:
                    kw_col = fn
                    break
            if kw_col is None:
                kw_col = reader.fieldnames[0]
                print(f"  (auto-detected keyword column: '{kw_col}' — first column)")

        other_cols = [c for c in reader.fieldnames if c != kw_col]
        keywords: list[str] = []
        extra: dict[str, list] = {c: [] for c in other_cols}

        for row in reader:
            kw = row[kw_col].strip()
            if not kw:
                continue
            keywords.append(kw)
            for c in other_cols:
                extra[c].append(row.get(c, ""))

    return kw_col, keywords, extra


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expand rheumatology keywords from a CSV using the synonym DB.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input",   help="Input CSV file path")
    parser.add_argument("--out",   default=None,
                        help="Output CSV path (default: <input>_expanded.csv)")
    parser.add_argument("--col",   default=None,
                        help="Name of the keyword column (auto-detected if omitted)")
    parser.add_argument("--format", choices=["long", "wide", "flat"],
                        default="long",
                        help="Output format: long | wide | flat (default: long)")
    parser.add_argument("--unknown", choices=["keep", "drop"],
                        default="keep",
                        help="How to handle unknown keywords: keep | drop (default: keep)")
    parser.add_argument("--demo",  action="store_true",
                        help="Run with sample_keywords.csv and show all three formats")
    args = parser.parse_args()

    # ── Demo mode ────────────────────────────────────────────────────────────
    if args.demo:
        _run_demo()
        return

    # ── Normal mode ──────────────────────────────────────────────────────────
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"ERROR: File not found: {in_path}")
        sys.exit(1)

    out_path = Path(args.out) if args.out else in_path.with_name(
        in_path.stem + "_expanded.csv"
    )

    print(f"\nReading   : {in_path}")
    kw_col, keywords, extra = read_csv(in_path, args.col)
    print(f"  Keyword column  : '{kw_col}'")
    print(f"  Keywords found  : {len(keywords)}")

    db = RheumatologyDB()
    results = [expand_keyword(db, kw) for kw in keywords]

    if args.unknown == "drop":
        keep_idx = [i for i, r in enumerate(results) if r["matched"]]
        dropped  = len(results) - len(keep_idx)
        results  = [results[i] for i in keep_idx]
        extra    = {c: [v[i] for i in keep_idx] for c, v in extra.items()}
        if dropped:
            print(f"  Dropped {dropped} unknown keyword(s)")

    matched   = sum(1 for r in results if r["matched"])
    unmatched = len(results) - matched
    print(f"  Matched         : {matched}")
    print(f"  Unmatched       : {unmatched}")

    fmt = args.format
    print(f"\nFormat    : {fmt}")
    print(f"Writing   : {out_path}")

    if fmt == "long":
        n = write_long(results, extra, out_path)
        print(f"  Rows written    : {n}  (one per keyword×variant)")
    elif fmt == "wide":
        n = write_wide(results, extra, out_path)
        max_v = max(r["total_variants"] for r in results) if results else 0
        print(f"  Rows written    : {n}  ({max_v} variant columns)")
    else:
        n = write_flat(results, extra, out_path)
        print(f"  Rows written    : {n}  (variants pipe-separated)")

    print(f"\nDone. Output saved to: {out_path}\n")
    db.close()


def _run_demo() -> None:
    sample = _HERE / "sample_keywords.csv"
    if not sample.exists():
        print(f"ERROR: sample_keywords.csv not found at {sample}")
        sys.exit(1)

    db = RheumatologyDB()
    kw_col, keywords, extra = read_csv(sample, None)
    results = [expand_keyword(db, kw) for kw in keywords]

    print(f"\n{'═'*70}")
    print(f"  EXPAND KEYWORDS DEMO  —  {len(keywords)} input keywords")
    print(f"{'═'*70}")

    matched   = sum(1 for r in results if r["matched"])
    unmatched = len(results) - matched
    total_v   = sum(r["total_variants"] for r in results if r["matched"])
    print(f"\n  Input keywords  : {len(keywords)}")
    print(f"  Matched         : {matched}")
    print(f"  Unmatched       : {unmatched}")
    print(f"  Total variants  : {total_v}  (across matched keywords)\n")

    # ── Preview: long format ─────────────────────────────────────────────
    print(f"{'─'*70}")
    print("  FORMAT: long  (one row per keyword × variant)")
    print(f"{'─'*70}")
    print(f"  {'keyword':<30} {'formal':<38} {'variant':<38} {'kind'}")
    print(f"  {'─'*30} {'─'*38} {'─'*38} {'─'*10}")
    for r in results[:4]:   # first 4 keywords
        for vr in r["variants"]:
            print(f"  {r['keyword']:<30} {r['formal']:<38} {vr['variant']:<38} {vr['kind']}")

    # ── Preview: wide format ─────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  FORMAT: wide  (one row per keyword, variant_N columns)")
    print(f"{'─'*70}")
    print(f"  {'keyword':<30} {'formal':<35} {'#':<4} variant_1  variant_2  variant_3 …")
    print(f"  {'─'*30} {'─'*35} {'─'*4} {'─'*40}")
    for r in results[:6]:
        v1 = r["variants"][0]["variant"] if len(r["variants"]) > 0 else ""
        v2 = r["variants"][1]["variant"] if len(r["variants"]) > 1 else ""
        v3 = r["variants"][2]["variant"] if len(r["variants"]) > 2 else ""
        print(f"  {r['keyword']:<30} {r['formal']:<35} {r['total_variants']:<4} {v1:<20} {v2:<20} {v3}")

    # ── Preview: flat format ─────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  FORMAT: flat  (one row per keyword, variants pipe-joined)")
    print(f"{'─'*70}")
    print(f"  {'keyword':<30} {'formal':<35} variants")
    print(f"  {'─'*30} {'─'*35} {'─'*40}")
    for r in results[:6]:
        flat = " | ".join(vr["variant"] for vr in r["variants"])
        truncated = flat[:55] + "…" if len(flat) > 55 else flat
        print(f"  {r['keyword']:<30} {r['formal']:<35} {truncated}")

    # ── Write all three formats ──────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  Writing output files …")
    print(f"{'─'*70}")
    for fmt, fn, writer in [
        ("long",  "sample_expanded_long.csv",  lambda r, e, p: write_long(r, e, p)),
        ("wide",  "sample_expanded_wide.csv",  lambda r, e, p: write_wide(r, e, p)),
        ("flat",  "sample_expanded_flat.csv",  lambda r, e, p: write_flat(r, e, p)),
    ]:
        out = _HERE / fn
        writer(results, {}, out)
        import os
        size = os.path.getsize(out)
        print(f"  {fmt:<6}  →  {fn}  ({size:,} bytes)")

    print(f"\n  Preview first 3 rows of sample_expanded_long.csv:")
    with open(_HERE / "sample_expanded_long.csv", newline="") as f:
        rows = list(csv.reader(f))
    for row in rows[:4]:
        print(f"    {', '.join(row)}")

    print()
    db.close()


if __name__ == "__main__":
    main()
