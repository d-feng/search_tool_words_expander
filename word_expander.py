#!/usr/bin/env python3
"""
word_expander.py
================
Domain-agnostic vocabulary expander.

Given any input word, returns all known surface-form variants by
searching a SQLite synonym database with four increasingly broad passes:

  Pass 1 -- exact case-insensitive match
  Pass 2 -- FTS5 prefix match on each token
  Pass 3 -- LIKE substring match on longest token
  Pass 4 -- per-token exact lookup (handles multi-word inputs)

Usage as a module
-----------------
    from word_expander import WordExpander

    expander = WordExpander()

    # seed with your own vocabulary
    expander.add("lupus", formal="systemic lupus erythematosus",
                 abbreviations=["SLE"],
                 synonyms=["lupus erythematosus"],
                 lay_terms=["lupus", "butterfly rash disease"])

    # expand any word
    print(expander.expand("lupus"))
    # -> ["systemic lupus erythematosus", "SLE", "lupus erythematosus", "lupus", ...]

    print(expander.expand("SLE"))          # abbreviation lookup
    print(expander.expand("lupu"))         # prefix match
    print(expander.expand("butterfly"))    # substring match

    # expand with full metadata
    for v in expander.variants("lupus"):
        print(v["kind"], v["variant"])

    # batch expand a list
    results = expander.expand_many(["lupus", "OA", "fibro"])
    # -> {"lupus": [...], "OA": [...], "fibro": [...]}

Usage from command line
-----------------------
    python word_expander.py "lupus"
    python word_expander.py "lupus" --kinds formal,abbreviation
    python word_expander.py "lupus" --related
    python word_expander.py --demo

    # Save results to CSV
    python word_expander.py "SLE" --db my_vocab.db --out results.csv
    python word_expander.py "butterfly" --db my_vocab.db --out results.csv --format flat
    python word_expander.py "SLE" --db my_vocab.db --out results.csv --format wide

CSV output formats
------------------
  long  (default)
        One row per variant.
        Columns: word, formal, variant, kind, match_pass, variant_index

        word   formal                          variant                kind        match_pass  variant_index
        SLE    systemic lupus erythematosus    systemic lupus...      formal      1           1
        SLE    systemic lupus erythematosus    SLE                    abbreviation 1          2
        SLE    systemic lupus erythematosus    lupus                  lay_term    1           3

  flat
        One row per input word. All variants pipe-joined in one cell.
        Columns: word, formal, matched, total_variants, variants

  wide
        One row per input word. Each variant in its own column.
        Columns: word, formal, total_variants, variant_1, variant_2, ...
"""

import re
import csv
import sys
import json
import sqlite3
import argparse
import urllib.request
import urllib.error
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Sequence

# Load .env from the same folder as this script (if present)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # python-dotenv not installed; rely on system env vars


# ============================================================
# Schema
# ============================================================

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS concepts (
    concept_id  TEXT PRIMARY KEY,
    formal      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS surface_forms (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    concept_id  TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    surface     TEXT NOT NULL,
    kind        TEXT NOT NULL
        CHECK(kind IN ('formal','abbreviation','synonym','lay_term','related'))
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_sf ON surface_forms(concept_id, surface);

CREATE VIRTUAL TABLE IF NOT EXISTS surface_fts USING fts5(
    surface,
    concept_id UNINDEXED,
    tokenize = "unicode61 remove_diacritics 2"
);

CREATE TRIGGER IF NOT EXISTS trg_ins AFTER INSERT ON surface_forms BEGIN
    INSERT INTO surface_fts(surface, concept_id) VALUES (new.surface, new.concept_id);
END;
CREATE TRIGGER IF NOT EXISTS trg_del AFTER DELETE ON surface_forms BEGIN
    DELETE FROM surface_fts WHERE rowid = old.rowid;
END;
"""

_KIND_ORDER = {
    "formal": 1, "abbreviation": 2,
    "synonym": 3, "lay_term": 4,
    "related": 5,
}


# ============================================================
# Variant result
# ============================================================

@dataclass
class Variant:
    """One surface-form variant returned by expand / variants."""
    variant:  str           # the surface form string
    kind:     str           # formal | abbreviation | synonym | lay_term | related
    concept:  str           # formal name of the source concept
    match_pass: int         # which pass found this concept (1-4, 0 = unknown)

    def __str__(self) -> str:
        return self.variant


# ============================================================
# WordExpander
# ============================================================

class WordExpander:
    """
    Domain-agnostic vocabulary expander backed by an in-process SQLite DB.

    Parameters
    ----------
    path:
        SQLite file path.  Defaults to ':memory:' (transient, no disk write).
        Pass a file path to persist the vocabulary across sessions.

    Example
    -------
        exp = WordExpander()
        exp.add("lupus",
                formal="systemic lupus erythematosus",
                abbreviations=["SLE"],
                synonyms=["lupus erythematosus", "Libman-Sacks disease"],
                lay_terms=["lupus", "butterfly rash disease"])
        print(exp.expand("lupus"))
        print(exp.expand("SLE"))
        print(exp.expand("lupu"))      # prefix
        print(exp.expand("butterfly")) # substring
    """

    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._conn.commit()

    # ----------------------------------------------------------
    # Vocabulary building
    # ----------------------------------------------------------

    def add(
        self,
        key: str,
        *,
        formal: str,
        abbreviations: list[str] | None = None,
        synonyms:      list[str] | None = None,
        lay_terms:     list[str] | None = None,
        related:       list[str] | None = None,
    ) -> None:
        """
        Add or update one concept in the vocabulary.

        Parameters
        ----------
        key:
            Primary lookup string (e.g. lay term or common name).
            Stored as a lay_term surface form if not already present.
        formal:
            The canonical / official name for this concept.
            Used as the concept_id (slugified) and always returned first.
        abbreviations:
            Short codes: "SLE", "OA", "RA" ...
        synonyms:
            Clinical / technical aliases.
        lay_terms:
            Patient-facing names, informal terms.
        related:
            Parent categories, associated conditions.
            Not returned by default — use include_related=True to include.
        """
        cid = _slug(formal)
        self._conn.execute(
            "INSERT INTO concepts(concept_id, formal) VALUES(?,?)"
            " ON CONFLICT(concept_id) DO UPDATE SET formal=excluded.formal",
            (cid, formal),
        )

        rows: list[tuple[str, str, str]] = [(cid, formal, "formal")]
        for s in abbreviations or []:
            rows.append((cid, s, "abbreviation"))
        for s in synonyms or []:
            rows.append((cid, s, "synonym"))
        for s in lay_terms or []:
            rows.append((cid, s, "lay_term"))

        # ensure the lookup key is indexed
        if key.lower() not in {r[1].lower() for r in rows}:
            rows.append((cid, key, "lay_term"))

        for s in related or []:
            rows.append((cid, s, "related"))

        self._conn.executemany(
            "INSERT OR IGNORE INTO surface_forms(concept_id, surface, kind)"
            " VALUES(?,?,?)",
            rows,
        )
        self._conn.commit()

    def add_many(self, entries: list[dict]) -> int:
        """
        Bulk-add from a list of dicts.  Each dict must have 'formal' and
        optionally 'key', 'abbreviations', 'synonyms', 'lay_terms', 'related'.

        Returns number of entries added.
        """
        for entry in entries:
            self.add(
                entry.get("key", entry["formal"]),
                formal=entry["formal"],
                abbreviations=entry.get("abbreviations"),
                synonyms=entry.get("synonyms"),
                lay_terms=entry.get("lay_terms"),
                related=entry.get("related"),
            )
        return len(entries)

    def remove(self, formal: str) -> None:
        """Remove a concept and all its surface forms."""
        self._conn.execute(
            "DELETE FROM concepts WHERE concept_id=?", (_slug(formal),)
        )
        self._conn.commit()

    def count(self) -> int:
        """Number of concepts in the vocabulary."""
        return self._conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]

    # ----------------------------------------------------------
    # Core: expand
    # ----------------------------------------------------------

    def expand(
        self,
        word: str,
        *,
        include_related: bool = False,
        kinds: list[str] | None = None,
        max_concepts: int = 5,
    ) -> list[str]:
        """
        Return a flat list of variant strings for *word*.

        The original word is always first if it appears in the results;
        if no match is found, returns [word].

        Parameters
        ----------
        word:           Input word or phrase.
        include_related: Also return 'related' terms.
        kinds:          Only return these kinds, e.g. ['formal','abbreviation'].
        max_concepts:   Cap on how many concepts contribute variants.

        Example
        -------
            expander.expand("lupus")
            # -> ["systemic lupus erythematosus", "SLE",
            #     "lupus erythematosus", "lupus", ...]
        """
        vs = self.variants(word, include_related=include_related,
                           kinds=kinds, max_concepts=max_concepts)
        if not vs:
            return [word]

        strings = [v.variant for v in vs]

        # Ensure original query appears somewhere in the list
        if word not in strings:
            strings.insert(0, word)

        return strings

    # ----------------------------------------------------------
    # Core: variants  (with full metadata)
    # ----------------------------------------------------------

    def variants(
        self,
        word: str,
        *,
        include_related: bool = False,
        kinds: list[str] | None = None,
        max_concepts: int = 5,
    ) -> list[Variant]:
        """
        Return a list of Variant objects for *word*, with kind + concept metadata.

        Same four-pass matching as expand(), but returns structured objects
        instead of plain strings.

        Example
        -------
            for v in expander.variants("lupus"):
                print(f"{v.kind:<14} {v.variant}  (from: {v.concept})")
        """
        word = word.strip()
        if not word:
            return []

        allowed = set(kinds) if kinds else {"formal", "abbreviation", "synonym", "lay_term"}
        if include_related:
            allowed.add("related")

        concept_hits: list[tuple[str, int]] = []   # (concept_id, pass_no)
        seen_cids: set[str] = set()

        def _add(cid: str, pass_no: int) -> None:
            if cid not in seen_cids and len(seen_cids) < max_concepts:
                seen_cids.add(cid)
                concept_hits.append((cid, pass_no))

        # Pass 1 -- exact case-insensitive surface form
        for row in self._conn.execute(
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
        ).fetchall():
            _add(row["concept_id"], 1)

        # Pass 2 -- FTS5 prefix on each token (min 3 chars)
        if len(seen_cids) < max_concepts:
            for token in _tokens(word, min_len=3):
                safe = token.replace('"', '""').rstrip("*") + "*"
                for row in self._conn.execute(
                    "SELECT DISTINCT concept_id FROM surface_fts"
                    " WHERE surface MATCH ? LIMIT ?",
                    (safe, max_concepts),
                ).fetchall():
                    _add(row["concept_id"], 2)
                if len(seen_cids) >= max_concepts:
                    break

        # Pass 3 -- LIKE substring on longest token (min 4 chars)
        if len(seen_cids) < max_concepts:
            long_tok = _longest_token(word, min_len=4)
            if long_tok:
                for row in self._conn.execute(
                    "SELECT DISTINCT sf.concept_id FROM surface_forms sf"
                    " WHERE lower(sf.surface) LIKE lower(?) LIMIT ?",
                    (f"%{long_tok}%", max_concepts),
                ).fetchall():
                    _add(row["concept_id"], 3)

        # Pass 4 -- per-token exact match (for "RA treatment" -> "RA")
        if len(seen_cids) < max_concepts:
            for token in _tokens(word, min_len=2):
                for row in self._conn.execute(
                    "SELECT concept_id FROM surface_forms"
                    " WHERE lower(surface) = lower(?) LIMIT ?",
                    (token, max_concepts),
                ).fetchall():
                    _add(row["concept_id"], 4)
                if len(seen_cids) >= max_concepts:
                    break

        if not concept_hits:
            return []

        # Collect surface forms from all matched concepts
        results: list[Variant] = []
        seen_surfaces: set[str] = set()

        for cid, pass_no in concept_hits:
            concept_row = self._conn.execute(
                "SELECT formal FROM concepts WHERE concept_id=?", (cid,)
            ).fetchone()
            formal = concept_row["formal"] if concept_row else cid

            for sf in self._conn.execute(
                "SELECT surface, kind FROM surface_forms WHERE concept_id=?", (cid,)
            ).fetchall():
                if sf["kind"] not in allowed:
                    continue
                key = sf["surface"].lower()
                if key in seen_surfaces:
                    continue
                seen_surfaces.add(key)
                results.append(Variant(
                    variant=sf["surface"],
                    kind=sf["kind"],
                    concept=formal,
                    match_pass=pass_no,
                ))

        results.sort(key=lambda v: (_KIND_ORDER.get(v.kind, 9), v.variant.lower()))
        return results

    # ----------------------------------------------------------
    # Batch expand
    # ----------------------------------------------------------

    def expand_many(
        self,
        words: Sequence[str],
        **kwargs,
    ) -> dict[str, list[str]]:
        """
        Expand a list of words, returning a dict of word -> variant list.

        Example
        -------
            expander.expand_many(["lupus", "OA", "fibro"])
            # -> {"lupus": [...], "OA": [...], "fibro": [...]}
        """
        return {w: self.expand(w, **kwargs) for w in words}

    # ----------------------------------------------------------
    # Fuzzy prefix search (returns formal names)
    # ----------------------------------------------------------

    def fuzzy(self, prefix: str, top_k: int = 10) -> list[str]:
        """
        FTS5 prefix search -- returns formal names of matching concepts.
        Useful for autocomplete: fuzzy("spondy") -> ["ankylosing spondylitis", ...]
        """
        safe = prefix.replace('"', '""').rstrip("*") + "*"
        rows = self._conn.execute(
            """SELECT DISTINCT c.formal
               FROM surface_fts fts
               JOIN concepts c ON c.concept_id = fts.concept_id
               WHERE fts.surface MATCH ?
               LIMIT ?""",
            (safe, top_k),
        ).fetchall()
        return [r["formal"] for r in rows]

    # ----------------------------------------------------------
    # Persistence helpers
    # ----------------------------------------------------------

    def save(self, path: str) -> None:
        """Save an in-memory DB to a file."""
        import sqlite3 as _s
        dest = _s.connect(path)
        self._conn.backup(dest)
        dest.close()

    @classmethod
    def load(cls, path: str) -> "WordExpander":
        """Open a previously saved DB file."""
        return cls(path=path)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self)  -> "WordExpander": return self
    def __exit__(self, *_) -> None:         self.close()


# ============================================================
# Helpers
# ============================================================

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

def _tokens(text: str, min_len: int = 3) -> list[str]:
    return [t for t in re.split(r"\s+", text.strip()) if len(t) >= min_len]

def _longest_token(text: str, min_len: int = 4) -> str | None:
    toks = sorted(_tokens(text, min_len), key=len, reverse=True)
    return toks[0] if toks else (text if len(text) >= min_len else None)


# ============================================================
# CLI
# ============================================================

def _demo() -> None:
    exp = WordExpander()

    # seed a small mixed vocabulary (medical + general)
    vocab = [
        dict(key="lupus",     formal="systemic lupus erythematosus",
             abbreviations=["SLE"],
             synonyms=["lupus erythematosus", "Libman-Sacks disease"],
             lay_terms=["lupus", "butterfly rash disease"]),
        dict(key="heart attack", formal="myocardial infarction",
             abbreviations=["MI", "AMI"],
             synonyms=["acute myocardial infarction", "cardiac infarction"],
             lay_terms=["heart attack"]),
        dict(key="bamboo spine", formal="ankylosing spondylitis",
             abbreviations=["AS"],
             synonyms=["Bechterew disease", "Marie-Strumpell disease", "spondylitis ankylosans"],
             lay_terms=["bamboo spine", "spinal arthritis", "spine fusion disease"]),
        dict(key="fibro",     formal="fibromyalgia",
             abbreviations=["FM", "FMS"],
             synonyms=["fibromyalgia syndrome", "fibrositis", "chronic widespread pain"],
             lay_terms=["fibro", "widespread pain"]),
        dict(key="machine learning", formal="machine learning",
             abbreviations=["ML"],
             synonyms=["statistical learning", "automated learning"],
             lay_terms=["AI training", "computer learning"]),
        dict(key="python",    formal="Python programming language",
             abbreviations=[],
             synonyms=["Python 3", "CPython"],
             lay_terms=["python", "python script"]),
    ]
    exp.add_many(vocab)

    test_words = [
        ("lupus",          "Pass 1 exact lay_term"),
        ("SLE",            "Pass 1 exact abbreviation"),
        ("lupu",           "Pass 2 FTS5 prefix"),
        ("butterfly",      "Pass 3 LIKE substring"),
        ("MI treatment",   "Pass 4 token split"),
        ("spondy",         "Pass 2 prefix"),
        ("fibro",          "Pass 1 exact"),
        ("ML",             "Pass 1 abbreviation"),
        ("learn",          "Pass 2/3 partial"),
        ("xyz_unknown",    "no match -> passthrough"),
    ]

    print("=" * 65)
    print("  WordExpander -- demo")
    print(f"  Vocabulary: {exp.count()} concepts")
    print("=" * 65)

    for word, note in test_words:
        result = exp.expand(word)
        print(f"\n  '{word}'  ({note})")
        print(f"  -> {result}")

    print("\n" + "=" * 65)
    print("  expand_many() batch")
    print("=" * 65)
    batch = exp.expand_many(["SLE", "heart attack", "fibro"])
    for w, variants in batch.items():
        print(f"\n  '{w}' -> {variants}")

    print("\n" + "=" * 65)
    print("  variants() with metadata")
    print("=" * 65)
    for v in exp.variants("bamboo spine"):
        print(f"  [{v.kind:<14}] {v.variant:<40} (concept: {v.concept}, pass: {v.match_pass})")

    print("\n" + "=" * 65)
    print("  kinds filter: abbreviations only")
    print("=" * 65)
    abbrs = exp.expand("lupus", kinds=["abbreviation"])
    print(f"  expand('lupus', kinds=['abbreviation']) -> {abbrs}")

    exp.close()


# ============================================================
# Embedding mode  (HuggingFace Inference API, no local model)
# ============================================================

# Known model shorthand -> HuggingFace model IDs
_EMBED_MODELS = {
    "sapbert":    "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    "biomedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "biosyn":     "NLP4Science/biosyn-biobert-bc5cdr-disease",
    "scibert":    "allenai/scibert_scivocab_uncased",
    "pubmedbert": "NLP4Science/biosyn-sapbert-BC5CDR-chemical",
}

# Built-in candidate biomedical vocabulary (used when no --db given)
_BIOMEDICAL_CANDIDATES = [
    # --- Immune cells ---
    "macrophage", "monocyte", "neutrophil", "eosinophil", "basophil",
    "mast cell", "dendritic cell", "natural killer cell", "NK cell",
    "T cell", "B cell", "plasma cell", "lymphocyte", "granulocyte",
    "regulatory T cell", "Treg", "cytotoxic T cell", "CTL", "CD8+ T cell",
    "helper T cell", "Th1 cell", "Th2 cell", "Th17 cell", "CD4+ T cell",
    "memory B cell", "memory T cell", "phagocyte", "antigen-presenting cell",
    "foam cell", "tissue-resident macrophage", "Kupffer cell", "microglia",
    "alveolar macrophage", "peritoneal macrophage", "osteoclast", "histiocyte",
    "giant cell", "mononuclear phagocyte", "M1 macrophage", "M2 macrophage",
    "tumor-associated macrophage", "interstitial macrophage",
    # --- Cytokines & mediators ---
    "cytokine", "chemokine", "interleukin", "interferon", "tumor necrosis factor",
    "TNF-alpha", "IL-1beta", "IL-6", "IL-8", "IL-10", "IL-12", "IL-17", "IL-23",
    "interferon-gamma", "IFN-gamma", "TGF-beta", "VEGF", "MCP-1", "CCL2",
    "CXCL8", "G-CSF", "M-CSF", "GM-CSF", "RANTES", "CCL5", "fractalkine",
    "eotaxin", "lymphotactin", "oncostatin M", "LIF", "adiponectin", "leptin",
    # --- Inflammation & signaling ---
    "inflammation", "inflammatory response", "innate immunity", "adaptive immunity",
    "NF-kB", "JAK-STAT", "MAPK pathway", "PI3K pathway", "toll-like receptor",
    "TLR4", "NOD receptor", "NLRP3 inflammasome", "complement system",
    "reactive oxygen species", "ROS", "oxidative stress", "nitric oxide",
    "prostaglandin", "leukotriene", "arachidonic acid", "cyclooxygenase", "COX-2",
    "apoptosis", "necrosis", "pyroptosis", "autophagy", "necroptosis",
    "phagocytosis", "pinocytosis", "endocytosis", "exocytosis",
    # --- Surface markers & receptors ---
    "CD14", "CD16", "CD68", "CD163", "CD11b", "CD86", "CD206", "CD64",
    "MHC class II", "HLA-DR", "Fc receptor", "pattern recognition receptor",
    "scavenger receptor", "mannose receptor", "complement receptor",
    # --- Immune molecules ---
    "antibody", "immunoglobulin", "IgG", "IgM", "IgA", "IgE",
    "antigen", "epitope", "major histocompatibility complex", "MHC",
    "T cell receptor", "TCR", "B cell receptor", "BCR",
    "complement", "opsonin", "cytotoxin", "perforin", "granzyme",
    # --- Rheumatic diseases ---
    "rheumatoid arthritis", "systemic lupus erythematosus", "SLE",
    "psoriatic arthritis", "ankylosing spondylitis", "osteoarthritis",
    "gout", "pseudogout", "fibromyalgia", "vasculitis", "scleroderma",
    "Sjogren syndrome", "polymyalgia rheumatica", "giant cell arteritis",
    "antiphospholipid syndrome", "mixed connective tissue disease",
    "dermatomyositis", "polymyositis", "Behcet disease",
    # --- Common diseases ---
    "diabetes mellitus", "type 2 diabetes", "hypertension", "atherosclerosis",
    "sepsis", "COVID-19", "asthma", "COPD", "heart failure", "stroke",
    "Alzheimer disease", "Parkinson disease", "multiple sclerosis",
    "cancer", "tumor", "carcinoma", "lymphoma", "leukemia",
    "HIV", "hepatitis", "liver cirrhosis", "acute kidney injury",
    "inflammatory bowel disease", "Crohn disease", "ulcerative colitis",
    "psoriasis", "atopic dermatitis", "allergic rhinitis",
    # --- Cell biology ---
    "cell proliferation", "cell differentiation", "cell migration",
    "cell adhesion", "cell signaling", "gene expression", "transcription factor",
    "protein kinase", "phosphorylation", "ubiquitination", "glycosylation",
    "extracellular matrix", "collagen", "fibronectin", "laminin",
    "matrix metalloproteinase", "MMP", "TIMP", "integrin", "selectin",
    "cytoskeleton", "actin", "tubulin", "mitochondria", "lysosome",
    # --- Anatomical structures ---
    "lymph node", "spleen", "thymus", "bone marrow", "blood vessel",
    "liver", "lung", "kidney", "brain", "skin", "joint", "synovium",
    "peritoneum", "pleura", "pericardium", "adipose tissue",
    # --- Pathology ---
    "fibrosis", "necrosis", "granuloma", "abscess", "edema",
    "thrombosis", "embolism", "ischemia", "infarction", "hemorrhage",
    "anemia", "leukocytosis", "lymphadenopathy", "splenomegaly",
    # --- Lab & biomarkers ---
    "C-reactive protein", "CRP", "erythrocyte sedimentation rate", "ESR",
    "ferritin", "fibrinogen", "procalcitonin", "troponin",
    "complete blood count", "CBC", "white blood cell", "WBC",
    "red blood cell", "RBC", "platelet", "hemoglobin", "hematocrit",
    "creatinine", "urea", "bilirubin", "ALT", "AST", "LDH",
    # --- Drugs & treatments ---
    "methotrexate", "hydroxychloroquine", "prednisone", "corticosteroid",
    "NSAID", "ibuprofen", "aspirin", "colchicine", "allopurinol",
    "TNF inhibitor", "biologics", "rituximab", "tocilizumab",
    "JAK inhibitor", "tofacitinib", "baricitinib", "upadacitinib",
]


def _hf_token() -> str:
    """Resolve HuggingFace token: env var -> cache file -> empty string."""
    for env in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        val = os.environ.get(env, "").strip()
        if val:
            return val
    cache = Path.home() / ".cache" / "huggingface" / "token"
    if cache.exists():
        return cache.read_text().strip()
    return ""


def _hf_embed(texts: list, model_id: str, token: str = "") -> list:
    """
    Call HuggingFace Inference API (feature-extraction) for a list of texts.
    Returns list of embedding vectors (list of floats).
    Raises RuntimeError on failure.
    """
    url = f"https://router.huggingface.co/hf-inference/models/{model_id}/pipeline/feature-extraction"
    payload = json.dumps({"inputs": texts}).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        raise RuntimeError(f"HF API error {e.code}: {body[:300]}") from e

    # result shape can be:
    #   [[vec]]        for single string input
    #   [[[vec]]]      for batch (list of sentences) -> take [i][0]
    #   [[token_vecs]] for token-level output -> take mean
    def _extract(item):
        if isinstance(item[0], float):         # already a flat vector
            return item
        if isinstance(item[0], list):
            inner = item[0]
            if isinstance(inner[0], float):    # [[vec]] - CLS token
                return inner
            # [[[token_vecs]]] - mean-pool all tokens
            import numpy as np
            arr = [row for row in item]
            return list(np.mean(arr, axis=0))
        return item

    return [_extract(r) for r in result]


def _cosine_sim(a, b):
    """Cosine similarity between two vectors (lists or numpy arrays)."""
    import numpy as np
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def _embed_expand(
    word: str,
    model_name: str = "sapbert",
    candidates: list = None,
    top_k: int = 15,
    token: str = "",
    threshold: float = 0.60,
) -> list:
    """
    Use HuggingFace Inference API to find the top-k semantically similar
    terms to *word* from the candidate list.

    Returns list of (term, score) tuples sorted by descending similarity.
    """
    import numpy as np

    model_id = _EMBED_MODELS.get(model_name.lower(), model_name)
    if candidates is None:
        candidates = _BIOMEDICAL_CANDIDATES

    # Deduplicate candidates, preserve order
    seen = set()
    unique_candidates = []
    for c in candidates:
        lc = c.lower()
        if lc not in seen:
            seen.add(lc)
            unique_candidates.append(c)

    all_texts = [word] + unique_candidates

    # Batch into chunks of 64 to respect API limits
    BATCH = 64
    all_vecs = []
    for i in range(0, len(all_texts), BATCH):
        chunk = all_texts[i:i + BATCH]
        vecs = _hf_embed(chunk, model_id, token)
        all_vecs.extend(vecs)

    query_vec = np.array(all_vecs[0], dtype=float)
    cand_vecs  = np.array(all_vecs[1:], dtype=float)

    # Normalise
    qn = np.linalg.norm(query_vec)
    cn = np.linalg.norm(cand_vecs, axis=1, keepdims=True)
    cn = np.where(cn == 0, 1, cn)
    scores = cand_vecs.dot(query_vec) / (cn.flatten() * (qn if qn else 1.0))

    ranked = sorted(
        zip(unique_candidates, scores.tolist()),
        key=lambda x: x[1], reverse=True,
    )
    return [(term, score) for term, score in ranked[:top_k] if score >= threshold]


def _write_csv(
    out_path: str,
    word: str,
    variant_rows: list,   # list[Variant]  OR  list[(term, score)]  for embed mode
    fmt: str,
    embed_mode: bool = False,
) -> None:
    """Write expansion results to a CSV file in long / flat / wide format.
    In embed_mode, variant_rows is a list of (term, score) tuples.
    """
    out = Path(out_path)

    if embed_mode:
        # ---- embed mode: (term, score) tuples ----
        terms   = [t for t, _ in variant_rows]
        formal  = terms[0] if terms else "(unknown)"
        matched = bool(variant_rows)

        if fmt == "long":
            fieldnames = ["word", "variant", "score", "variant_index"]
            rows = [
                {"word": word, "variant": t, "score": round(s, 4), "variant_index": i}
                for i, (t, s) in enumerate(variant_rows, 1)
            ]
        elif fmt == "flat":
            fieldnames = ["word", "matched", "total_variants", "variants"]
            rows = [{"word": word, "matched": matched,
                     "total_variants": len(terms),
                     "variants": " | ".join(terms)}]
        else:  # wide
            variant_cols = {"variant_" + str(i): t for i, t in enumerate(terms, 1)}
            fieldnames = ["word", "total_variants"] + list(variant_cols.keys())
            rows = [{"word": word, "total_variants": len(terms), **variant_cols}]

    else:
        # ---- DB mode: list[Variant] ----
        formal = next(
            (v.concept for v in variant_rows if v.kind == "formal"),
            variant_rows[0].concept if variant_rows else "(unknown)",
        )
        matched = bool(variant_rows)

        if fmt == "long":
            fieldnames = ["word", "formal", "variant", "kind", "match_pass", "variant_index"]
            rows = [
                {"word": word, "formal": formal, "variant": v.variant,
                 "kind": v.kind, "match_pass": v.match_pass, "variant_index": i}
                for i, v in enumerate(variant_rows, 1)
            ]
        elif fmt == "flat":
            fieldnames = ["word", "formal", "matched", "total_variants", "variants"]
            rows = [{"word": word, "formal": formal, "matched": matched,
                     "total_variants": len(variant_rows),
                     "variants": " | ".join(v.variant for v in variant_rows)}]
        else:  # wide
            variant_strings = [v.variant for v in variant_rows]
            variant_cols = {"variant_" + str(i): s for i, s in enumerate(variant_strings, 1)}
            fieldnames = ["word", "formal", "total_variants"] + list(variant_cols.keys())
            rows = [{"word": word, "formal": formal,
                     "total_variants": len(variant_strings), **variant_cols}]

    file_exists = out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    mode = "appended to" if file_exists else "created"
    print(f"  CSV {mode}: {out}  ({len(rows)} row{'s' if len(rows) != 1 else ''})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expand any word into vocabulary variants",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("word",        nargs="?",   help="Word to expand")
    parser.add_argument("--demo",      action="store_true", help="Run built-in demo")

    # DB mode options
    parser.add_argument("--db",        default=":memory:", metavar="PATH",
                        help="SQLite DB path for lexical mode (default: in-memory)")
    parser.add_argument("--kinds",     default=None,
                        help="Comma-separated kinds: formal,abbreviation,synonym,lay_term,related")
    parser.add_argument("--related",   action="store_true", help="Include related terms")
    parser.add_argument("--max",       type=int, default=5, metavar="N",
                        help="Max source concepts in DB mode (default 5)")

    # Embedding mode options
    parser.add_argument("--embed",     default=None, metavar="MODEL",
                        help=("Use HuggingFace embedding model instead of DB lookup. "
                              "MODEL can be a shorthand (sapbert, biomedbert, biosyn, scibert) "
                              "or a full HF model ID. Requires internet connection. "
                              "Example: --embed sapbert"))
    parser.add_argument("--top-k",    type=int, default=15, metavar="K",
                        help="Number of top results to return in embed mode (default 15)")
    parser.add_argument("--threshold", type=float, default=0.60, metavar="T",
                        help="Minimum cosine similarity score to include (default 0.60)")
    parser.add_argument("--hf-token",  default="", metavar="TOKEN",
                        help="HuggingFace API token (or set HF_TOKEN env var)")

    # Output options
    parser.add_argument("--out",       default=None,  metavar="FILE.csv",
                        help="Write results to CSV (appends if file already exists)")
    parser.add_argument("--format",    default="long", choices=["long", "flat", "wide"],
                        metavar="FORMAT",
                        help="CSV format: long (default), flat, or wide")

    args = parser.parse_args()

    if args.demo:
        _demo()
        return

    if not args.word:
        parser.print_help()
        sys.exit(0)

    # ------------------------------------------------------------------ #
    # EMBEDDING MODE  (--embed MODEL)
    # ------------------------------------------------------------------ #
    if args.embed:
        model_name = args.embed
        model_id   = _EMBED_MODELS.get(model_name.lower(), model_name)
        token      = args.hf_token or _hf_token()

        print(f"\nEmbed mode: '{args.word}'  model={model_id}")
        print(f"  Encoding {1 + len(_BIOMEDICAL_CANDIDATES)} terms via HF Inference API ...")

        try:
            results = _embed_expand(
                args.word,
                model_name=model_name,
                top_k=args.top_k,
                token=token,
                threshold=args.threshold,
            )
        except RuntimeError as exc:
            print(f"\nError calling HF API: {exc}")
            print("Tip: a free HF token is required. Get one at https://huggingface.co/settings/tokens")
            print("     then pass --hf-token hf_xxxx  or  set HF_TOKEN env var.")
            sys.exit(1)

        print(f"\nVariants for '{args.word}'  ({len(results)} total, threshold={args.threshold}):")
        for i, (term, score) in enumerate(results, 1):
            print(f"  {i:02d}. {term:<45}  score={score:.4f}")
        print()

        if args.out:
            _write_csv(args.out, args.word, results, fmt=args.format, embed_mode=True)
        return

    # ------------------------------------------------------------------ #
    # DB / LEXICAL MODE  (default)
    # ------------------------------------------------------------------ #
    exp = WordExpander(path=args.db)
    if exp.count() == 0 and args.db == ":memory:":
        print("No vocabulary loaded. Use --db to point to a saved DB,")
        print("or use --embed sapbert for embedding-based lookup (no DB needed).")
        print("Run --demo to see a self-contained example.")
        exp.close()
        sys.exit(0)

    kinds = [k.strip() for k in args.kinds.split(",")] if args.kinds else None

    variant_rows = exp.variants(
        args.word,
        include_related=args.related,
        kinds=kinds,
        max_concepts=args.max,
    )
    result = [v.variant for v in variant_rows]

    print(f"\nVariants for '{args.word}'  ({len(result)} total):")
    for i, v in enumerate(result, 1):
        print(f"  {i:02d}. {v}")
    print()

    if args.out:
        _write_csv(args.out, args.word, variant_rows, fmt=args.format, embed_mode=False)

    exp.close()


if __name__ == "__main__":
    main()
