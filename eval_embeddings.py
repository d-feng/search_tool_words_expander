#!/usr/bin/env python3
"""
eval_embeddings.py
==================
LLM-as-judge evaluation for word_expander.py embedding results.

Given a query word and the list of candidates returned by an embedding model,
Claude judges each candidate on two axes:

  1. RELEVANT  -- Is this a valid synonym / closely related term for the query?
  2. CATEGORY  -- Does it belong to the same semantic category as the query?
                  e.g.  query="macrophage" (cell type)
                        "chemokine" -> category mismatch (signaling molecule)
                        "osteoclast" -> category match (cell type)

Outputs
-------
  - Console table with PASS / FLAG status per result
  - Optional CSV with full judgment details
  - Summary statistics: precision, category_precision, flagged list

Usage
-----
  # Evaluate a specific results CSV produced by word_expander.py
  python eval_embeddings.py results.csv --query macrophage

  # Run embedding + eval in one step (requires --embed and --hf-token)
  python eval_embeddings.py --query macrophage --embed sapbert --hf-token hf_xxx

  # Save judgment output
  python eval_embeddings.py results.csv --query macrophage --out judgments.csv

  # Use a different Anthropic model as judge
  python eval_embeddings.py results.csv --query macrophage --judge claude-haiku-4-5-20251001

  # Batch: evaluate multiple queries from a CSV
  python eval_embeddings.py --batch queries.csv --embed sapbert --hf-token hf_xxx --out judgments.csv
"""

import os
import csv
import sys
import json
import time
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict

# Load .env from the same folder as this script (if present)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # python-dotenv not installed; rely on system env vars


# ============================================================
# Data structures
# ============================================================

@dataclass
class Candidate:
    variant: str
    score: float        # cosine similarity from embedding model
    variant_index: int


@dataclass
class Judgment:
    query: str
    variant: str
    embed_score: float
    relevant: bool          # is this a valid synonym / related term?
    category_match: bool    # does it share the semantic category with the query?
    query_category: str     # e.g. "cell type", "disease", "cytokine"
    variant_category: str   # e.g. "signaling molecule", "inflammatory process"
    flag: str               # "PASS", "WRONG_CATEGORY", "NOT_RELEVANT", "BORDERLINE"
    reason: str             # short explanation from the judge


# ============================================================
# LLM judge
# ============================================================

_JUDGE_SYSTEM = """\
You are a biomedical expert evaluating the quality of a biomedical term expansion system.
You will be given:
  - A QUERY word
  - A CANDIDATE term returned by an embedding model as a "variant" of the query

Your job is to judge the candidate on two axes:

1. RELEVANT: Is this candidate a valid synonym, closely related term, or
   same-concept variant of the query? A synonym or near-synonym = True.
   A loosely associated term in the same field = borderline.
   An unrelated term = False.

2. CATEGORY_MATCH: Does the candidate belong to the same semantic category as
   the query? For example:
     - "macrophage" is a CELL TYPE. "monocyte" is also a cell type -> match.
     - "macrophage" is a CELL TYPE. "chemokine" is a signaling molecule -> mismatch.
     - "macrophage" is a CELL TYPE. "inflammation" is a process -> mismatch.
   Common biomedical categories: cell type, disease, cytokine, signaling molecule,
   inflammatory process, drug, anatomical structure, lab marker, surface receptor,
   gene/protein, immune process, metabolic process, pathological finding.

Return your judgment as a JSON object with exactly these fields:
{
  "relevant": true or false,
  "category_match": true or false,
  "query_category": "<category of the query>",
  "variant_category": "<category of the candidate>",
  "flag": "PASS" | "WRONG_CATEGORY" | "NOT_RELEVANT" | "BORDERLINE",
  "reason": "<one sentence explanation>"
}

Flag rules:
  PASS          -> relevant=true  AND category_match=true
  WRONG_CATEGORY -> relevant=true  AND category_match=false  (semantically close but wrong type)
  NOT_RELEVANT  -> relevant=false (genuinely unrelated)
  BORDERLINE    -> relevant=true  AND category_match=false but the association is useful in context

Respond with ONLY the JSON object, no other text.
"""

_JUDGE_USER = """\
Query:     {query}
Candidate: {candidate}
"""


def _resolve_api_key(explicit: str = "") -> str:
    """Find Anthropic API key: argument > env var."""
    if explicit:
        return explicit
    for var in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return ""


def judge_candidate(
    query: str,
    candidate: str,
    embed_score: float,
    client,
    model: str = "claude-haiku-4-5-20251001",
) -> Judgment:
    """Call Claude to judge a single (query, candidate) pair."""
    response = client.messages.create(
        model=model,
        max_tokens=256,
        system=_JUDGE_SYSTEM,
        messages=[{
            "role": "user",
            "content": _JUDGE_USER.format(query=query, candidate=candidate),
        }],
    )
    raw = response.content[0].text.strip()

    # Parse JSON — be tolerant of markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: mark as parse error
        data = {
            "relevant": False,
            "category_match": False,
            "query_category": "unknown",
            "variant_category": "unknown",
            "flag": "PARSE_ERROR",
            "reason": f"Could not parse judge response: {raw[:100]}",
        }

    return Judgment(
        query=query,
        variant=candidate,
        embed_score=embed_score,
        relevant=data.get("relevant", False),
        category_match=data.get("category_match", False),
        query_category=data.get("query_category", "unknown"),
        variant_category=data.get("variant_category", "unknown"),
        flag=data.get("flag", "UNKNOWN"),
        reason=data.get("reason", ""),
    )


def judge_all(
    query: str,
    candidates: list,   # list of Candidate
    client,
    model: str = "claude-haiku-4-5-20251001",
    delay: float = 0.15,
) -> list:
    """Judge all candidates, return list of Judgment."""
    judgments = []
    for cand in candidates:
        j = judge_candidate(query, cand.variant, cand.score, client, model)
        judgments.append(j)
        time.sleep(delay)   # gentle rate limiting
    return judgments


# ============================================================
# Summary & display
# ============================================================

_FLAG_SYMBOL = {
    "PASS":           "  OK  ",
    "WRONG_CATEGORY": " CATEG",
    "NOT_RELEVANT":   " IRREL",
    "BORDERLINE":     " BRDRL",
    "PARSE_ERROR":    " ERROR",
    "UNKNOWN":        "  ???  ",
}

_FLAG_COLOR = {
    "PASS":           "\033[32m",   # green
    "WRONG_CATEGORY": "\033[33m",   # yellow
    "NOT_RELEVANT":   "\033[31m",   # red
    "BORDERLINE":     "\033[36m",   # cyan
    "PARSE_ERROR":    "\033[35m",   # magenta
}
_RESET = "\033[0m"


def print_results(query: str, judgments: list, model_name: str = "") -> None:
    header = f"  Eval: '{query}'"
    if model_name:
        header += f"  [{model_name}]"
    print()
    print("=" * 75)
    print(header)
    print("=" * 75)
    print(f"  {'#':>3}  {'Flag':<8}  {'Score':>6}  {'Variant':<40}  Reason")
    print("  " + "-" * 72)

    for i, j in enumerate(judgments, 1):
        sym   = _FLAG_SYMBOL.get(j.flag, "  ???  ")
        color = _FLAG_COLOR.get(j.flag, "")
        flag_str = f"{color}{sym}{_RESET}" if sys.stdout.isatty() else sym
        reason_short = j.reason[:50] + ("…" if len(j.reason) > 50 else "")
        print(f"  {i:>3}  {flag_str}  {j.embed_score:>6.4f}  {j.variant:<40}  {reason_short}")

    print()
    _print_summary(judgments)


def _print_summary(judgments: list) -> None:
    total   = len(judgments)
    if total == 0:
        print("  No results to summarize.")
        return

    passed   = sum(1 for j in judgments if j.flag == "PASS")
    categ    = sum(1 for j in judgments if j.flag == "WRONG_CATEGORY")
    irrel    = sum(1 for j in judgments if j.flag == "NOT_RELEVANT")
    border   = sum(1 for j in judgments if j.flag == "BORDERLINE")
    flagged  = categ + irrel

    print(f"  Total candidates : {total}")
    print(f"  PASS             : {passed}  ({100*passed/total:.0f}%)")
    print(f"  WRONG_CATEGORY   : {categ}   ({100*categ/total:.0f}%)")
    print(f"  NOT_RELEVANT     : {irrel}   ({100*irrel/total:.0f}%)")
    print(f"  BORDERLINE       : {border}  ({100*border/total:.0f}%)")
    print(f"  Flagged total    : {flagged}  ({100*flagged/total:.0f}%)")

    if flagged:
        print()
        print("  Flagged items:")
        for j in judgments:
            if j.flag not in ("PASS",):
                sym = _FLAG_SYMBOL.get(j.flag, "???")
                print(f"    [{sym.strip()}] {j.variant}  ->  {j.variant_category}  |  {j.reason}")
    print()


# ============================================================
# CSV I/O
# ============================================================

def load_results_csv(path: str, query: str) -> list:
    """Load a results CSV written by word_expander.py (long format)."""
    candidates = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = row.get("word", "").strip()
            if query and word.lower() != query.lower():
                continue
            variant = row.get("variant", "").strip()
            try:
                score = float(row.get("score", 0))
            except ValueError:
                score = 0.0
            idx = int(row.get("variant_index", 0))
            if variant:
                candidates.append(Candidate(variant=variant, score=score, variant_index=idx))
    return candidates


def write_judgments_csv(path: str, judgments: list, append: bool = False) -> None:
    fieldnames = [
        "query", "variant", "embed_score",
        "flag", "relevant", "category_match",
        "query_category", "variant_category", "reason",
    ]
    exists = Path(path).exists()
    mode = "a" if (append and exists) else "w"
    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w" or not exists:
            writer.writeheader()
        for j in judgments:
            writer.writerow(asdict(j))
    action = "Appended to" if (append and exists) else "Saved"
    print(f"  {action} judgments CSV: {path}  ({len(judgments)} rows)")


# ============================================================
# Inline embedding (reuse word_expander logic)
# ============================================================

def run_embedding(query: str, embed_model: str, hf_token: str,
                  top_k: int = 15, threshold: float = 0.60) -> list:
    """Run word_expander._embed_expand and return list[Candidate]."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "word_expander", Path(__file__).parent / "word_expander.py"
    )
    we = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(we)

    print(f"  Embedding '{query}' with model={embed_model} ...")
    results = we._embed_expand(
        query, model_name=embed_model,
        top_k=top_k, token=hf_token, threshold=threshold,
    )
    return [Candidate(variant=t, score=s, variant_index=i)
            for i, (t, s) in enumerate(results, 1)]


# ============================================================
# Main
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LLM-as-judge evaluation for word_expander.py embedding results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("input_csv", nargs="?", metavar="RESULTS.csv",
                   help="CSV file from word_expander.py (long format). "
                        "If omitted, use --embed to generate results inline.")

    # Query
    p.add_argument("--query",    required=True, metavar="WORD",
                   help="The query word that was expanded (e.g. macrophage)")

    # Inline embedding
    p.add_argument("--embed",    default=None, metavar="MODEL",
                   help="Run embedding inline instead of reading a CSV. "
                        "Same shorthands as word_expander.py (sapbert, biomedbert, ...)")
    p.add_argument("--hf-token", default="", metavar="TOKEN",
                   help="HuggingFace token for embedding API")
    p.add_argument("--top-k",   type=int, default=15)
    p.add_argument("--threshold", type=float, default=0.60)

    # Judge settings
    p.add_argument("--judge",    default="claude-haiku-4-5-20251001", metavar="MODEL",
                   help="Anthropic model to use as judge (default: claude-haiku-4-5-20251001)")
    p.add_argument("--api-key",  default="", metavar="KEY",
                   help="Anthropic API key (or set ANTHROPIC_API_KEY env var)")

    # Output
    p.add_argument("--out",      default=None, metavar="FILE.csv",
                   help="Write judgment results to CSV")
    p.add_argument("--append",   action="store_true",
                   help="Append to --out file instead of overwriting")

    # Batch mode
    p.add_argument("--batch",    default=None, metavar="QUERIES.csv",
                   help="CSV with a 'query' column — evaluate each query in turn")

    return p


def run_single(query: str, candidates: list, client, args) -> list:
    if not candidates:
        print(f"  No candidates found for '{query}'. Nothing to evaluate.")
        return []
    print(f"  Judging {len(candidates)} candidates for '{query}' ...")
    judgments = judge_all(query, candidates, client, model=args.judge)
    print_results(query, judgments, model_name=args.embed or "")
    return judgments


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Resolve Anthropic API key
    api_key = _resolve_api_key(args.api_key)
    if not api_key:
        print("Error: Anthropic API key required.")
        print("  Set ANTHROPIC_API_KEY env var or pass --api-key sk-ant-xxx")
        sys.exit(1)

    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    all_judgments = []

    # ---- Batch mode ----
    if args.batch:
        queries = []
        with open(args.batch, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            col = next((c for c in reader.fieldnames
                        if c.lower() in ("query", "word", "keyword", "term")), None)
            if col is None:
                print(f"Error: could not find a query column in {args.batch}")
                sys.exit(1)
            for row in reader:
                q = row[col].strip()
                if q:
                    queries.append(q)

        print(f"Batch mode: {len(queries)} queries from {args.batch}")

        for query in queries:
            if args.embed:
                hf_token = args.hf_token or os.environ.get("HF_TOKEN", "")
                candidates = run_embedding(query, args.embed, hf_token,
                                           top_k=args.top_k, threshold=args.threshold)
            elif args.input_csv:
                candidates = load_results_csv(args.input_csv, query)
            else:
                print(f"  Skipping '{query}': no --embed or input CSV provided.")
                continue

            jj = run_single(query, candidates, client, args)
            all_judgments.extend(jj)

    # ---- Single query mode ----
    else:
        query = args.query

        if args.embed:
            hf_token = args.hf_token or os.environ.get("HF_TOKEN", "")
            candidates = run_embedding(query, args.embed, hf_token,
                                       top_k=args.top_k, threshold=args.threshold)
        elif args.input_csv:
            candidates = load_results_csv(args.input_csv, query)
        else:
            parser.print_help()
            sys.exit(0)

        all_judgments = run_single(query, candidates, client, args)

    # ---- Write output CSV ----
    if args.out and all_judgments:
        write_judgments_csv(args.out, all_judgments, append=args.append)


if __name__ == "__main__":
    main()
