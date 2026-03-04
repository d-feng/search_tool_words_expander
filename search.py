#!/usr/bin/env python3
"""
rheumatology_search/search.py
==============================
Standalone script for rheumatology terminology lookup and synonym expansion.

Modes
-----
  python search.py                        # interactive shell
  python search.py "bamboo spine"         # single query
  python search.py --demo                 # run built-in demo
  python search.py --export synonyms.db   # persist DB to disk
  python search.py --fuzzy "spondy"       # fuzzy prefix search
  python search.py --list                 # list all 30 concepts
  python search.py --stats                # show DB statistics

Embedding backends (optional — requires extra install)
------------------------------------------------------
  python search.py --embed sapbert "bamboo spine"
  python search.py --embed biomedbert "OA"
"""

import sys
import os
import re
import json
import sqlite3
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


# ============================================================
# Data model
# ============================================================

@dataclass
class SynonymEntry:
    formal: str
    abbreviations: list[str] = field(default_factory=list)
    synonyms: list[str] = field(default_factory=list)
    lay_terms: list[str] = field(default_factory=list)
    related: list[str] = field(default_factory=list)

    def all_variations(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for t in [self.formal] + self.abbreviations + self.synonyms + self.lay_terms:
            k = t.lower()
            if k not in seen:
                seen.add(k)
                result.append(t)
        return result


# ============================================================
# Rheumatology synonym database (48 concepts)
# ============================================================

_ENTRIES: list[tuple[str, SynonymEntry]] = [
    # ── Degenerative Joint Disease ───────────────────────────────────────
    ("osteoarthritis", SynonymEntry(
        formal="osteoarthritis",
        abbreviations=["OA", "DJD"],
        synonyms=["degenerative joint disease", "degenerative arthritis",
                  "hypertrophic arthritis", "osteoarthrosis"],
        lay_terms=["wear and tear arthritis", "joint degeneration",
                   "bone on bone", "arthrosis"],
        related=["joint disease", "musculoskeletal disease"],
    )),
    ("chondromalacia patellae", SynonymEntry(
        formal="chondromalacia patellae",
        abbreviations=["CMP"],
        synonyms=["patellofemoral pain syndrome", "patellofemoral syndrome",
                  "patellofemoral chondromalacia"],
        lay_terms=["runner's knee", "kneecap pain", "knee cartilage damage"],
        related=["knee disorder", "patellofemoral disorder"],
    )),
    ("degenerative disc disease", SynonymEntry(
        formal="degenerative disc disease",
        abbreviations=["DDD"],
        synonyms=["spondylosis", "disc degeneration",
                  "intervertebral disc degeneration", "discogenic pain"],
        lay_terms=["disc disease", "worn discs", "back disc degeneration"],
        related=["spinal disorder", "back pain"],
    )),
    # ── Inflammatory Arthritis ───────────────────────────────────────────
    ("rheumatoid arthritis", SynonymEntry(
        formal="rheumatoid arthritis",
        abbreviations=["RA"],
        synonyms=["inflammatory arthritis", "atrophic arthritis"],
        lay_terms=["RA", "arthritis"],
        related=["autoimmune disease", "joint disease"],
    )),
    ("psoriatic arthritis", SynonymEntry(
        formal="psoriatic arthritis",
        abbreviations=["PsA"],
        synonyms=["arthritis psoriatica", "psoriasis-related arthritis"],
        lay_terms=["psoriasis arthritis", "psoriatic joint disease"],
        related=["inflammatory arthritis", "autoimmune arthritis", "psoriasis"],
    )),
    ("ankylosing spondylitis", SynonymEntry(
        formal="ankylosing spondylitis",
        abbreviations=["AS"],
        synonyms=["Marie-Strümpell disease", "Bechterew disease",
                  "spondylitis ankylosans", "rheumatoid spondylitis"],
        lay_terms=["bamboo spine", "spinal arthritis", "spine fusion disease"],
        related=["spondyloarthritis", "inflammatory arthritis"],
    )),
    ("axial spondyloarthritis", SynonymEntry(
        formal="axial spondyloarthritis",
        abbreviations=["axSpA", "nr-axSpA"],
        synonyms=["non-radiographic axial spondyloarthritis",
                  "axial spondylarthritis", "spondyloarthropathy"],
        lay_terms=["axial SpA", "spinal spondyloarthritis"],
        related=["spondyloarthritis", "inflammatory arthritis",
                 "ankylosing spondylitis"],
    )),
    ("reactive arthritis", SynonymEntry(
        formal="reactive arthritis",
        abbreviations=["ReA"],
        synonyms=["Reiter syndrome", "Reiter's disease",
                  "urogenital reactive arthritis", "post-infectious arthritis"],
        lay_terms=["reactive joint disease", "infection-triggered arthritis"],
        related=["spondyloarthritis", "inflammatory arthritis"],
    )),
    ("undifferentiated inflammatory arthritis", SynonymEntry(
        formal="undifferentiated inflammatory arthritis",
        abbreviations=["UIA"],
        synonyms=["undifferentiated arthritis", "early inflammatory arthritis"],
        lay_terms=["unclassified arthritis", "early arthritis"],
        related=["inflammatory arthritis"],
    )),
    ("juvenile idiopathic arthritis", SynonymEntry(
        formal="juvenile idiopathic arthritis",
        abbreviations=["JIA"],
        synonyms=["juvenile rheumatoid arthritis", "juvenile chronic arthritis",
                  "Still disease", "Still's disease"],
        lay_terms=["childhood arthritis", "kids arthritis", "juvenile arthritis"],
        related=["inflammatory arthritis", "pediatric rheumatology"],
    )),
    # ── Crystal Arthritis ───────────────────────────────────────────────
    ("gout", SynonymEntry(
        formal="gout",
        abbreviations=[],
        synonyms=["gouty arthritis", "hyperuricemia", "urate crystal arthritis",
                  "podagra", "tophaceous gout"],
        lay_terms=["gout", "uric acid arthritis", "big toe arthritis"],
        related=["crystal arthritis", "metabolic disease"],
    )),
    ("calcium pyrophosphate deposition disease", SynonymEntry(
        formal="calcium pyrophosphate deposition disease",
        abbreviations=["CPPD", "CPP"],
        synonyms=["pseudogout", "chondrocalcinosis",
                  "pyrophosphate arthropathy",
                  "calcium pyrophosphate crystal arthritis"],
        lay_terms=["pseudogout", "fake gout", "calcium crystal arthritis"],
        related=["crystal arthritis", "joint disease"],
    )),
    # ── Connective Tissue Diseases ───────────────────────────────────────
    ("lupus", SynonymEntry(
        formal="systemic lupus erythematosus",
        abbreviations=["SLE"],
        synonyms=["lupus erythematosus", "disseminated lupus erythematosus",
                  "Libman-Sacks disease"],
        lay_terms=["lupus", "lupus disease"],
        related=["autoimmune disease", "connective tissue disease"],
    )),
    ("sjogrens syndrome", SynonymEntry(
        formal="Sjögren syndrome",
        abbreviations=["SS", "pSS", "SjS"],
        synonyms=["Sjögren's syndrome", "sicca syndrome",
                  "primary Sjögren syndrome", "secondary Sjögren syndrome",
                  "keratoconjunctivitis sicca"],
        lay_terms=["dry eye syndrome", "dry mouth disease",
                   "sicca disease", "Sjogrens"],
        related=["autoimmune disease", "connective tissue disease"],
    )),
    ("systemic sclerosis", SynonymEntry(
        formal="systemic sclerosis",
        abbreviations=["SSc"],
        synonyms=["scleroderma", "progressive systemic sclerosis",
                  "diffuse cutaneous systemic sclerosis",
                  "limited cutaneous systemic sclerosis",
                  "CREST syndrome"],
        lay_terms=["scleroderma", "hard skin disease", "skin hardening disease"],
        related=["connective tissue disease", "autoimmune disease"],
    )),
    ("mixed connective tissue disease", SynonymEntry(
        formal="mixed connective tissue disease",
        abbreviations=["MCTD"],
        synonyms=["Sharp syndrome", "overlap syndrome",
                  "mixed autoimmune disease"],
        lay_terms=["mixed CTD", "overlap connective tissue disease"],
        related=["connective tissue disease", "autoimmune disease"],
    )),
    ("undifferentiated connective tissue disease", SynonymEntry(
        formal="undifferentiated connective tissue disease",
        abbreviations=["UCTD"],
        synonyms=["early connective tissue disease",
                  "unclassified connective tissue disease"],
        lay_terms=["undifferentiated CTD", "early autoimmune disease"],
        related=["connective tissue disease", "autoimmune disease"],
    )),
    # ── Soft Tissue & Chronic Pain ───────────────────────────────────────
    ("fibromyalgia", SynonymEntry(
        formal="fibromyalgia",
        abbreviations=["FM", "FMS"],
        synonyms=["fibromyalgia syndrome", "fibrositis",
                  "fibromyositis", "chronic widespread pain"],
        lay_terms=["fibro", "widespread pain syndrome", "tender point disease"],
        related=["chronic pain", "central sensitization"],
    )),
    ("myofascial pain syndrome", SynonymEntry(
        formal="myofascial pain syndrome",
        abbreviations=["MPS"],
        synonyms=["myofascial syndrome", "trigger point pain",
                  "myofascial trigger point pain"],
        lay_terms=["trigger point pain", "muscle knot pain", "myofascial pain"],
        related=["chronic pain", "musculoskeletal pain"],
    )),
    ("bursitis", SynonymEntry(
        formal="bursitis",
        abbreviations=[],
        synonyms=["bursal inflammation", "trochanteric bursitis",
                  "olecranon bursitis", "subacromial bursitis",
                  "prepatellar bursitis"],
        lay_terms=["bursa pain", "shoulder bursitis", "hip bursitis"],
        related=["soft tissue disease", "musculoskeletal pain"],
    )),
    ("tendinitis", SynonymEntry(
        formal="tendinitis",
        abbreviations=[],
        synonyms=["tendinopathy", "tendonitis", "tendon inflammation",
                  "Achilles tendinitis", "rotator cuff tendinitis",
                  "lateral epicondylitis", "medial epicondylitis"],
        lay_terms=["tendon pain", "tennis elbow", "golfer's elbow",
                   "tendon injury", "tendinosis"],
        related=["soft tissue disease", "musculoskeletal pain"],
    )),
    ("polymyalgia rheumatica", SynonymEntry(
        formal="polymyalgia rheumatica",
        abbreviations=["PMR"],
        synonyms=["polymyalgia arteritica", "senile rheumatic gout"],
        lay_terms=["shoulder and hip girdle pain", "PMR",
                   "morning stiffness disease"],
        related=["inflammatory disease", "giant cell arteritis"],
    )),
    # ── Vasculitis ───────────────────────────────────────────────────────
    ("giant cell arteritis", SynonymEntry(
        formal="giant cell arteritis",
        abbreviations=["GCA"],
        synonyms=["temporal arteritis", "cranial arteritis",
                  "Horton disease", "granulomatous arteritis"],
        lay_terms=["temporal artery inflammation", "temple artery disease"],
        related=["vasculitis", "polymyalgia rheumatica"],
    )),
    ("granulomatosis with polyangiitis", SynonymEntry(
        formal="granulomatosis with polyangiitis",
        abbreviations=["GPA"],
        synonyms=["Wegener granulomatosis", "Wegener's granulomatosis",
                  "necrotizing granulomatous vasculitis"],
        lay_terms=["Wegener's disease", "airway vasculitis"],
        related=["ANCA-associated vasculitis", "vasculitis"],
    )),
    ("polyarteritis nodosa", SynonymEntry(
        formal="polyarteritis nodosa",
        abbreviations=["PAN"],
        synonyms=["periarteritis nodosa", "necrotizing arteritis",
                  "Kussmaul disease"],
        lay_terms=["medium vessel vasculitis"],
        related=["vasculitis"],
    )),
    # ── Muscle Inflammatory Diseases ─────────────────────────────────────
    ("dermatomyositis", SynonymEntry(
        formal="dermatomyositis",
        abbreviations=["DM"],
        synonyms=["inflammatory dermatomyopathy", "juvenile dermatomyositis"],
        lay_terms=["skin muscle inflammation"],
        related=["inflammatory myopathy", "autoimmune disease"],
    )),
    ("polymyositis", SynonymEntry(
        formal="polymyositis",
        abbreviations=["PM"],
        synonyms=["inflammatory polymyopathy", "idiopathic inflammatory myopathy"],
        lay_terms=["muscle inflammation disease"],
        related=["inflammatory myopathy", "autoimmune disease"],
    )),
    # ── Bone & Metabolic ─────────────────────────────────────────────────
    ("osteoporosis", SynonymEntry(
        formal="osteoporosis",
        abbreviations=["OP"],
        synonyms=["bone mineral density loss", "porous bone disease",
                  "senile osteoporosis", "postmenopausal osteoporosis"],
        lay_terms=["brittle bone disease", "bone loss", "weak bones", "thin bones"],
        related=["metabolic bone disease", "fracture risk"],
    )),
    # ── Other ─────────────────────────────────────────────────────────────
    ("antiphospholipid syndrome", SynonymEntry(
        formal="antiphospholipid syndrome",
        abbreviations=["APS", "APLS"],
        synonyms=["Hughes syndrome", "antiphospholipid antibody syndrome",
                  "lupus anticoagulant syndrome",
                  "anticardiolipin antibody syndrome"],
        lay_terms=["sticky blood syndrome", "blood clotting autoimmune disease",
                   "Hughes disease"],
        related=["autoimmune disease", "thrombophilia"],
    )),
    ("behcet disease", SynonymEntry(
        formal="Behçet disease",
        abbreviations=["BD"],
        synonyms=["Behçet's syndrome", "Behcet syndrome",
                  "Adamantiades-Behçet disease", "triple symptom complex"],
        lay_terms=["Silk Road disease", "Behcets", "Behçet's"],
        related=["vasculitis", "autoimmune disease"],
    )),
]

# Category metadata for display
CATEGORIES = {
    "Degenerative Joint Disease":          ["osteoarthritis", "chondromalacia patellae", "degenerative disc disease"],
    "Inflammatory Arthritis":              ["rheumatoid arthritis", "psoriatic arthritis", "ankylosing spondylitis",
                                            "axial spondyloarthritis", "reactive arthritis",
                                            "undifferentiated inflammatory arthritis", "juvenile idiopathic arthritis"],
    "Crystal Arthritis":                   ["gout", "calcium pyrophosphate deposition disease"],
    "Connective Tissue Diseases":          ["systemic lupus erythematosus", "Sjögren syndrome",
                                            "systemic sclerosis", "mixed connective tissue disease",
                                            "undifferentiated connective tissue disease"],
    "Soft Tissue & Chronic Pain":          ["fibromyalgia", "myofascial pain syndrome", "bursitis",
                                            "tendinitis", "polymyalgia rheumatica"],
    "Vasculitis":                          ["giant cell arteritis", "granulomatosis with polyangiitis",
                                            "polyarteritis nodosa"],
    "Muscle Inflammatory Diseases":        ["dermatomyositis", "polymyositis"],
    "Bone & Metabolic Disorders":          ["osteoporosis"],
    "Other Rheumatologic Conditions":      ["antiphospholipid syndrome", "Behçet disease"],
}


# ============================================================
# SQLite embedded database
# ============================================================

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS concepts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    concept_id  TEXT UNIQUE NOT NULL,
    formal      TEXT NOT NULL,
    metadata    TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS surface_forms (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    concept_id  TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    surface     TEXT NOT NULL,
    kind        TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_surface
    ON surface_forms(concept_id, surface);

CREATE VIRTUAL TABLE IF NOT EXISTS surface_fts USING fts5(
    surface,
    concept_id UNINDEXED,
    tokenize = "unicode61 remove_diacritics 2"
);

CREATE TRIGGER IF NOT EXISTS trg_surface_insert AFTER INSERT ON surface_forms BEGIN
    INSERT INTO surface_fts(surface, concept_id) VALUES (new.surface, new.concept_id);
END;

CREATE TRIGGER IF NOT EXISTS trg_surface_delete AFTER DELETE ON surface_forms BEGIN
    DELETE FROM surface_fts WHERE rowid = old.rowid;
END;
"""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class RheumatologyDB:
    """
    SQLite-backed synonym database pre-loaded with 30 rheumatology concepts.
    Pass path=':memory:' (default) for in-process use, or a file path to persist.
    """

    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._conn.commit()
        self._load_entries()

    def _load_entries(self) -> None:
        """Seed DB from built-in _ENTRIES list (idempotent)."""
        for key, entry in _ENTRIES:
            cid = _slug(entry.formal)
            self._conn.execute(
                """INSERT INTO concepts(concept_id, formal)
                   VALUES(?,?) ON CONFLICT(concept_id) DO NOTHING""",
                (cid, entry.formal),
            )
            rows = [(cid, entry.formal, "formal")]
            for s in entry.abbreviations:
                rows.append((cid, s, "abbreviation"))
            for s in entry.synonyms:
                rows.append((cid, s, "synonym"))
            for s in entry.lay_terms:
                rows.append((cid, s, "lay_term"))
            # Also index the lookup key if not already present
            if key.lower() not in {r[1].lower() for r in rows}:
                rows.append((cid, key, "lay_term"))
            for s in entry.related:
                rows.append((cid, s, "related"))
            self._conn.executemany(
                "INSERT OR IGNORE INTO surface_forms(concept_id,surface,kind) VALUES(?,?,?)",
                rows,
            )
        self._conn.commit()

    # ── Lookup ────────────────────────────────────────────────────────────

    def get(self, term: str) -> SynonymEntry | None:
        """Resolve any surface form (case-insensitive) to a SynonymEntry."""
        row = self._conn.execute(
            """SELECT sf.concept_id FROM surface_forms sf
               WHERE lower(sf.surface) = lower(?)
               ORDER BY CASE sf.kind
                 WHEN 'formal'       THEN 1
                 WHEN 'abbreviation' THEN 2
                 WHEN 'synonym'      THEN 3
                 WHEN 'lay_term'     THEN 4
                 WHEN 'related'      THEN 5 ELSE 6 END
               LIMIT 1""",
            (term,),
        ).fetchone()

        if row is None:
            safe = term.replace('"', '""')
            row = self._conn.execute(
                "SELECT concept_id FROM surface_fts WHERE surface MATCH ? LIMIT 1",
                (f'"{safe}"',),
            ).fetchone()

        return self._build(row["concept_id"]) if row else None

    def expand(self, query: str) -> list[str]:
        """Return all variants for query, or [query] if unknown."""
        entry = self.get(query)
        if not entry:
            return [query]
        variants = entry.all_variations()
        if query not in variants:
            variants.insert(0, query)
        return variants

    def fuzzy(self, prefix: str, top_k: int = 10) -> list[str]:
        """FTS5 prefix search — returns formal names of matching concepts."""
        safe = prefix.replace('"', '""').rstrip("*") + "*"
        rows = self._conn.execute(
            """SELECT DISTINCT c.formal FROM surface_fts fts
               JOIN concepts c ON c.concept_id = fts.concept_id
               WHERE fts.surface MATCH ? LIMIT ?""",
            (safe, top_k),
        ).fetchall()
        return [r["formal"] for r in rows]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]

    def all_formals(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT formal FROM concepts ORDER BY formal"
        ).fetchall()
        return [r["formal"] for r in rows]

    def stats(self) -> dict:
        concepts = self._conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
        surfaces = self._conn.execute("SELECT COUNT(*) FROM surface_forms").fetchone()[0]
        by_kind  = self._conn.execute(
            "SELECT kind, COUNT(*) AS n FROM surface_forms GROUP BY kind ORDER BY n DESC"
        ).fetchall()
        return {
            "concepts": concepts,
            "total_surface_forms": surfaces,
            "by_kind": {r["kind"]: r["n"] for r in by_kind},
        }

    # ── Internal ─────────────────────────────────────────────────────────

    def _build(self, concept_id: str) -> SynonymEntry:
        concept = self._conn.execute(
            "SELECT formal FROM concepts WHERE concept_id=?", (concept_id,)
        ).fetchone()
        rows = self._conn.execute(
            "SELECT surface, kind FROM surface_forms WHERE concept_id=?",
            (concept_id,),
        ).fetchall()
        abbrs, syns, lays, related = [], [], [], []
        for r in rows:
            k = r["kind"]
            if k == "abbreviation": abbrs.append(r["surface"])
            elif k == "synonym":    syns.append(r["surface"])
            elif k == "lay_term":   lays.append(r["surface"])
            elif k == "related":    related.append(r["surface"])
        return SynonymEntry(
            formal=concept["formal"],
            abbreviations=abbrs, synonyms=syns,
            lay_terms=lays, related=related,
        )

    # ── generate_variants ─────────────────────────────────────────────
    #
    # Four-pass strategy so any input word finds variants even when it
    # is partial, misspelled, or only loosely related to a concept:
    #
    #   Pass 1  Exact case-insensitive surface-form match
    #           "fibro"  ->  fibromyalgia entry  (direct hit)
    #
    #   Pass 2  FTS5 prefix search on every token in the input
    #           "spondy" ->  degenerative disc disease, ankylosing
    #                        spondylitis, axial spondyloarthritis
    #
    #   Pass 3  SQL LIKE substring search across all surface forms
    #           "arth"   ->  every concept whose any surface form
    #                        contains "arth" anywhere
    #
    #   Pass 4  Per-token exact lookup (for multi-word inputs where
    #           one token alone is a known surface form)
    #           "bamboo" ->  no hit, but "spine" -> no hit either;
    #           full phrase "bamboo spine" hits on Pass 1 directly.
    #           Useful for "RA treatment" -> RA -> rheumatoid arthritis
    #
    # Results from all passing passes are merged and deduplicated.
    # Each variant is tagged with its kind and source concept so
    # callers can filter (e.g. abbreviations only, synonyms only).

    def generate_variants(
        self,
        word: str,
        *,
        include_related: bool = False,
        kinds: list[str] | None = None,
        max_concepts: int = 5,
    ) -> list[dict]:
        """
        Generate all vocabulary variants for *word* using four-pass matching.

        Parameters
        ----------
        word:
            Input word or phrase — exact, partial, or abbreviation.
        include_related:
            If True, also include 'related' surface forms (parent categories,
            associated conditions).  Default False.
        kinds:
            Filter to specific variant kinds, e.g. ['formal','abbreviation'].
            None = all kinds (formal, abbreviation, synonym, lay_term, and
            optionally related).
        max_concepts:
            Maximum number of source concepts to pull variants from.
            Prevents very short tokens (e.g. "a") from matching everything.

        Returns
        -------
        list of dicts, deduplicated, ordered by kind priority then alpha:
            {
                "variant":  str,   # the surface form string
                "kind":     str,   # formal | abbreviation | synonym | lay_term | related
                "concept":  str,   # formal name of the source concept
                "pass":     int,   # which pass matched (1-4)
            }

        Example
        -------
            db = RheumatologyDB()
            for v in db.generate_variants("spondy"):
                print(v["kind"], v["variant"])
        """
        word = word.strip()
        if not word:
            return []

        allowed_kinds = set(kinds) if kinds else {
            "formal", "abbreviation", "synonym", "lay_term"
        }
        if include_related:
            allowed_kinds.add("related")

        matched_concept_ids: list[tuple[str, int]] = []   # (concept_id, pass_no)
        seen_cids: set[str] = set()

        def _add_cid(cid: str, pass_no: int) -> None:
            if cid not in seen_cids and len(seen_cids) < max_concepts:
                seen_cids.add(cid)
                matched_concept_ids.append((cid, pass_no))

        # ── Pass 1: exact surface-form match ─────────────────────────────
        rows = self._conn.execute(
            """SELECT sf.concept_id FROM surface_forms sf
               WHERE lower(sf.surface) = lower(?)
               ORDER BY CASE sf.kind
                 WHEN 'formal'       THEN 1
                 WHEN 'abbreviation' THEN 2
                 WHEN 'synonym'      THEN 3
                 WHEN 'lay_term'     THEN 4
                 ELSE 5 END
               LIMIT ?""",
            (word, max_concepts),
        ).fetchall()
        for r in rows:
            _add_cid(r["concept_id"], 1)

        # ── Pass 2: FTS5 prefix on each token ────────────────────────────
        if len(seen_cids) < max_concepts:
            tokens = [t for t in re.split(r"\s+", word) if len(t) >= 3]
            for token in tokens:
                safe = token.replace('"', '""').rstrip("*") + "*"
                fts_rows = self._conn.execute(
                    """SELECT DISTINCT fts.concept_id
                       FROM surface_fts fts
                       WHERE fts.surface MATCH ?
                       LIMIT ?""",
                    (safe, max_concepts),
                ).fetchall()
                for r in fts_rows:
                    _add_cid(r["concept_id"], 2)
                if len(seen_cids) >= max_concepts:
                    break

        # ── Pass 3: LIKE substring search ────────────────────────────────
        if len(seen_cids) < max_concepts:
            # Use the longest single token to reduce noise
            tokens_by_len = sorted(
                [t for t in re.split(r"\s+", word) if len(t) >= 4],
                key=len, reverse=True,
            )
            token = tokens_by_len[0] if tokens_by_len else (word if len(word) >= 4 else None)
            if token:
                like_rows = self._conn.execute(
                    """SELECT DISTINCT sf.concept_id
                       FROM surface_forms sf
                       WHERE lower(sf.surface) LIKE lower(?)
                       LIMIT ?""",
                    (f"%{token}%", max_concepts),
                ).fetchall()
                for r in like_rows:
                    _add_cid(r["concept_id"], 3)

        # ── Pass 4: per-token exact lookup ───────────────────────────────
        if len(seen_cids) < max_concepts:
            tokens = [t for t in re.split(r"\s+", word) if len(t) >= 2]
            for token in tokens:
                tok_rows = self._conn.execute(
                    """SELECT sf.concept_id FROM surface_forms sf
                       WHERE lower(sf.surface) = lower(?)
                       LIMIT ?""",
                    (token, max_concepts),
                ).fetchall()
                for r in tok_rows:
                    _add_cid(r["concept_id"], 4)
                if len(seen_cids) >= max_concepts:
                    break

        if not matched_concept_ids:
            return [{"variant": word, "kind": "unknown", "concept": "(unknown)", "pass": 0}]

        # ── Collect all surface forms from matched concepts ───────────────
        KIND_ORDER = {"formal": 1, "abbreviation": 2, "synonym": 3,
                      "lay_term": 4, "related": 5, "unknown": 6}

        results: list[dict] = []
        seen_variants: set[str] = set()
        cid_to_pass = {cid: p for cid, p in matched_concept_ids}

        for cid, pass_no in matched_concept_ids:
            concept = self._conn.execute(
                "SELECT formal FROM concepts WHERE concept_id=?", (cid,)
            ).fetchone()
            formal = concept["formal"] if concept else cid

            sf_rows = self._conn.execute(
                "SELECT surface, kind FROM surface_forms WHERE concept_id=?",
                (cid,),
            ).fetchall()

            for row in sf_rows:
                kind    = row["kind"]
                variant = row["surface"]
                if kind not in allowed_kinds:
                    continue
                key = variant.lower()
                if key in seen_variants:
                    continue
                seen_variants.add(key)
                results.append({
                    "variant": variant,
                    "kind":    kind,
                    "concept": formal,
                    "pass":    pass_no,
                })

        # Sort: by kind priority, then alphabetically within kind
        results.sort(key=lambda r: (KIND_ORDER.get(r["kind"], 9), r["variant"].lower()))
        return results

    def variant_strings(
        self,
        word: str,
        *,
        include_related: bool = False,
        kinds: list[str] | None = None,
        max_concepts: int = 5,
    ) -> list[str]:
        """
        Convenience wrapper — returns plain list of variant strings.

        Example
        -------
            db.variant_strings("spondy")
            # -> ['ankylosing spondylitis', 'AS', 'degenerative disc disease', ...]
        """
        return [r["variant"] for r in self.generate_variants(
            word,
            include_related=include_related,
            kinds=kinds,
            max_concepts=max_concepts,
        )]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


# ============================================================
# Optional: biomedical embedding (SapBERT etc.)
# ============================================================

def _load_embed_model(model_key: str):
    """Load a HuggingFace biomedical model. Requires torch + transformers."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        print("ERROR: torch and transformers are required for embedding mode.")
        print("Install with:  pip install torch transformers")
        sys.exit(1)

    MODEL_MAP = {
        "sapbert":      "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        "biomedbert":   "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "biosyn":       "NLP4Science/biosyn-biobert-bc5cdr",
        "scibert":      "allenai/scibert_scivocab_uncased",
    }
    hf_id = MODEL_MAP.get(model_key, model_key)
    print(f"Loading {hf_id} …")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(device)
    model.eval()

    def encode(texts: list[str]) -> list[list[float]]:
        enc = tokenizer(texts, padding=True, truncation=True,
                        max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc)
        vecs = out.last_hidden_state[:, 0, :]   # CLS pooling
        vecs = torch.nn.functional.normalize(vecs, p=2, dim=1)
        return vecs.cpu().tolist()

    return encode


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb + 1e-9)


def embed_search(db: RheumatologyDB, encode, query: str, top_k: int = 5):
    """
    Embed all variants of query, embed all concept formal names,
    and return top_k by max cosine similarity.
    """
    variants   = db.expand(query)
    formals    = db.all_formals()

    print(f"\nEncoding {len(variants)} query variants …")
    q_vecs  = encode(variants)

    print(f"Encoding {len(formals)} concept names …")
    c_vecs  = encode(formals)

    # Best variant score per concept
    scores: dict[str, float] = {}
    best_via: dict[str, str] = {}
    for qi, qv in enumerate(q_vecs):
        for ci, cv in enumerate(c_vecs):
            s = _cosine(qv, cv)
            fn = formals[ci]
            if fn not in scores or s > scores[fn]:
                scores[fn] = s
                best_via[fn] = variants[qi]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [(fn, sc, best_via[fn]) for fn, sc in ranked]


# ============================================================
# Display helpers
# ============================================================

W = 72

def _hr(char="─"): print(char * W)

def _show_entry(query: str, entry: SynonymEntry) -> None:
    _hr()
    print(f"  Query : {query!r}")
    print(f"  Formal: {entry.formal}")
    if entry.abbreviations:
        print(f"  Abbr  : {', '.join(entry.abbreviations)}")
    variants = entry.all_variations()
    print(f"\n  All variants ({len(variants)} total):")
    for i, v in enumerate(variants, 1):
        tag = ""
        if v == entry.formal:           tag = "  [formal]"
        elif v in entry.abbreviations:  tag = "  [abbr]"
        elif v in entry.synonyms:       tag = "  [synonym]"
        elif v in entry.lay_terms:      tag = "  [lay term]"
        print(f"    {i:02d}. {v}{tag}")
    if entry.related:
        print(f"\n  Related: {', '.join(entry.related)}")
    _hr()


def _run_demo(db: RheumatologyDB) -> None:
    demo_queries = [
        ("bamboo spine",            "Degenerative"),
        ("runner's knee",           "Degenerative"),
        ("spondylosis",             "Degenerative"),
        ("PsA",                     "Inflammatory"),
        ("Reiter syndrome",         "Inflammatory"),
        ("Still's disease",         "Inflammatory"),
        ("podagra",                 "Crystal"),
        ("pseudogout",              "Crystal"),
        ("sicca syndrome",          "Connective Tissue"),
        ("CREST syndrome",          "Connective Tissue"),
        ("fibro",                   "Soft Tissue"),
        ("tennis elbow",            "Soft Tissue"),
        ("morning stiffness disease","Soft Tissue"),
        ("temporal arteritis",      "Vasculitis"),
        ("Wegener's granulomatosis","Vasculitis"),
        ("brittle bone disease",    "Bone"),
        ("Hughes syndrome",         "Other"),
        ("Silk Road disease",       "Other"),
    ]

    print("\n" + "═" * W)
    print("  RHEUMATOLOGY TERMINOLOGY SEARCH — DEMO")
    print("═" * W)
    print(f"\n  DB loaded: {db.count()} concepts\n")

    print(f"  {'Query':<35} {'→ Formal name':<38} {'Category'}")
    print(f"  {'─'*35} {'─'*38} {'─'*18}")
    for q, cat in demo_queries:
        entry = db.get(q)
        formal = entry.formal if entry else "(not found)"
        print(f"  {q:<35} {formal:<38} {cat}")

    print(f"\n{'─'*W}")
    print("  QUERY EXPANSION EXAMPLES")
    print(f"{'─'*W}")
    for q in ["bamboo spine", "GCA", "fibro", "CPPD", "scleroderma"]:
        variants = db.expand(q)
        print(f"\n  '{q}'  →  {len(variants)} variants")
        for v in variants:
            print(f"    • {v}")

    print(f"\n{'─'*W}")
    print("  FUZZY PREFIX SEARCH")
    print(f"{'─'*W}")
    for prefix in ["spondy", "vasc", "fibro", "anky", "psoria", "behc"]:
        results = db.fuzzy(prefix)
        print(f"  '{prefix}*'  →  {results}")

    print(f"\n{'─'*W}")
    print("  DB STATISTICS")
    print(f"{'─'*W}")
    s = db.stats()
    print(f"  Concepts          : {s['concepts']}")
    print(f"  Total surface forms: {s['total_surface_forms']}")
    for kind, n in s["by_kind"].items():
        print(f"    {kind:<15}: {n}")
    print()


def _list_all(db: RheumatologyDB) -> None:
    print(f"\n{'═'*W}")
    print("  ALL RHEUMATOLOGY CONCEPTS BY CATEGORY")
    print(f"{'═'*W}")
    for cat, formals in CATEGORIES.items():
        print(f"\n  ── {cat} ──")
        for formal in formals:
            entry = db.get(formal)
            if entry:
                abbrs = f"  [{', '.join(entry.abbreviations)}]" if entry.abbreviations else ""
                print(f"    • {entry.formal}{abbrs}")


# ============================================================
# Interactive shell
# ============================================================

def _interactive(db: RheumatologyDB) -> None:
    print(f"\n{'═'*W}")
    print("  Rheumatology Synonym Search  (type 'quit' to exit)")
    print(f"  Commands: lookup <term>  |  fuzzy <prefix>  |  list  |  stats")
    print(f"{'═'*W}\n")

    while True:
        try:
            raw = input("search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not raw or raw.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        parts = raw.split(None, 1)
        cmd   = parts[0].lower()
        arg   = parts[1] if len(parts) > 1 else ""

        if cmd == "fuzzy" and arg:
            results = db.fuzzy(arg)
            if results:
                print(f"\n  '{arg}*' matches:")
                for r in results:
                    print(f"    • {r}")
            else:
                print(f"  No matches for '{arg}*'")
            print()

        elif cmd == "list":
            _list_all(db)
            print()

        elif cmd == "stats":
            s = db.stats()
            print(f"\n  Concepts: {s['concepts']}   Surface forms: {s['total_surface_forms']}")
            for k, n in s["by_kind"].items():
                print(f"    {k:<15}: {n}")
            print()

        elif cmd == "lookup" and arg:
            entry = db.get(arg)
            if entry:
                _show_entry(arg, entry)
            else:
                print(f"  '{arg}' not found.\n")

        else:
            # Default: treat entire input as a search term
            entry = db.get(raw)
            if entry:
                _show_entry(raw, entry)
            else:
                # Try fuzzy
                results = db.fuzzy(raw.split()[0], top_k=5)
                if results:
                    print(f"  '{raw}' not found exactly. Fuzzy suggestions:")
                    for r in results:
                        print(f"    • {r}")
                else:
                    print(f"  '{raw}' not found.")
                print()


# ============================================================
# CLI entry point
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rheumatology terminology synonym search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("query",        nargs="?",      help="Term to look up")
    parser.add_argument("--demo",       action="store_true", help="Run built-in demo")
    parser.add_argument("--list",       action="store_true", help="List all concepts")
    parser.add_argument("--stats",      action="store_true", help="Show DB statistics")
    parser.add_argument("--fuzzy",      metavar="PREFIX",    help="FTS5 prefix search")
    parser.add_argument("--export",     metavar="PATH",      help="Save DB to file")
    parser.add_argument("--embed",      metavar="MODEL",
                        help="Embedding model: sapbert|biomedbert|biosyn|scibert")
    parser.add_argument("--top-k",      type=int, default=5, help="Results for embed mode")
    parser.add_argument("--variants",   metavar="WORD",
                        help="Generate all vocabulary variants for a word (4-pass matching)")
    parser.add_argument("--kinds",      metavar="KINDS", default=None,
                        help="Filter variant kinds, comma-separated: formal,abbreviation,synonym,lay_term,related")
    parser.add_argument("--related",    action="store_true",
                        help="Include related terms in --variants output")
    parser.add_argument("--max-concepts", type=int, default=5,
                        help="Max source concepts for --variants (default 5)")
    args = parser.parse_args()

    db_path = args.export if args.export else ":memory:"
    db = RheumatologyDB(db_path)

    if args.export:
        print(f"DB saved to: {args.export}  ({db.count()} concepts)")

    if args.demo:
        _run_demo(db)

    elif args.list:
        _list_all(db)
        print()

    elif args.stats:
        s = db.stats()
        print(f"\nConcepts: {s['concepts']}   Surface forms: {s['total_surface_forms']}")
        for k, n in s["by_kind"].items():
            print(f"  {k:<15}: {n}")
        print()

    elif args.fuzzy:
        results = db.fuzzy(args.fuzzy)
        print(f"\n'{args.fuzzy}*' matches: {results}\n")

    elif args.variants:
        kinds = [k.strip() for k in args.kinds.split(",")] if args.kinds else None
        results = db.generate_variants(
            args.variants,
            include_related=args.related,
            kinds=kinds,
            max_concepts=args.max_concepts,
        )
        # Group by concept for display
        from collections import defaultdict
        by_concept: dict = defaultdict(list)
        for r in results:
            by_concept[r["concept"]].append(r)

        print(f"\nVariants for '{args.variants}'  ({len(results)} total from {len(by_concept)} concept(s))\n")
        KIND_COLOUR = {"formal": "formal", "abbreviation": "abbr",
                       "synonym": "synonym", "lay_term": "lay", "related": "related"}
        for concept, rows in by_concept.items():
            print(f"  [{concept}]")
            for r in rows:
                tag = f"[{KIND_COLOUR.get(r['kind'], r['kind'])}]"
                print(f"    {tag:<13}  {r['variant']}")
            print()

    elif args.query and args.embed:
        encode  = _load_embed_model(args.embed)
        results = embed_search(db, encode, args.query, top_k=args.top_k)
        print(f"\nSemantic search for '{args.query}' using {args.embed}:\n")
        for rank, (formal, score, via) in enumerate(results, 1):
            print(f"  {rank}. {formal:<45}  score={score:.4f}  (via '{via}')")
        print()

    elif args.query:
        entry = db.get(args.query)
        if entry:
            _show_entry(args.query, entry)
        else:
            results = db.fuzzy(args.query.split()[0], top_k=5)
            print(f"\n'{args.query}' not found.")
            if results:
                print(f"Fuzzy suggestions: {results}")
            print()

    else:
        _interactive(db)

    db.close()


if __name__ == "__main__":
    main()
