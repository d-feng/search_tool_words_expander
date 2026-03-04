# Rheumatology Terminology Search — Installation Guide

A self-contained Python script for resolving rheumatology terminology:
lay terms → formal names, abbreviation expansion, fuzzy prefix search,
and optional semantic search via biomedical BERT embeddings (SapBERT etc.).

---

## Requirements

| Requirement | Details |
|---|---|
| Python | 3.10 or newer |
| Standard library | `sqlite3`, `re`, `json`, `argparse` — all built-in |
| Zero extra installs | Core lookup and fuzzy search work with no pip installs |
| Optional (embeddings) | `torch`, `transformers` — only needed for `--embed` mode |

---

## Quick Start (no install needed)

```bash
# 1. Navigate to this folder
cd rheumatology_search

# 2. Single term lookup
python search.py "bamboo spine"

# 3. Run the full demo
python search.py --demo

# 4. Interactive shell
python search.py
```

That's it — no virtual environment, no pip, no dependencies.

---

## Installation Options

### Option A — Zero dependencies (recommended for getting started)

Works out of the box. Supports:
- Exact and case-insensitive lookup
- Abbreviation resolution (`AS`, `GCA`, `CPPD` …)
- Lay term resolution (`bamboo spine`, `runner's knee` …)
- FTS5 fuzzy prefix search (`spondy*`, `vasc*` …)
- Query expansion (all 30+ variants per concept)
- Persistent SQLite export

```bash
# No install needed — run directly
python search.py --demo
```

---

### Option B — word_expander.py + eval_embeddings.py (API-based, no local model)

`word_expander.py` expands any term via the HuggingFace Inference API (no local
model download). `eval_embeddings.py` then uses Claude as a judge to flag
category mismatches in the results.

**Step 1 — Create a virtual environment (recommended)**

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

**Step 2 — Install dependencies**

```bash
pip install anthropic python-dotenv
```

| Package | Purpose |
|---|---|
| `anthropic` | Claude API client — required for `eval_embeddings.py` LLM judge |
| `python-dotenv` | Loads API keys from `.env` file automatically |

No PyTorch or local model download needed — all embedding is done via the
HuggingFace Inference API over HTTPS.

**Step 3 — Add your API keys to `.env`**

Edit the `.env` file in this folder and fill in your keys:

```
HF_TOKEN=hf_xxxx          # free at https://huggingface.co/settings/tokens
ANTHROPIC_API_KEY=sk-ant-xxxx   # from https://console.anthropic.com
```

Both scripts load `.env` automatically — no need to set system environment variables.

**Step 4 — Run word_expander.py**

```bash
# Expand a term using SapBERT via HF Inference API
python word_expander.py "macrophage" --embed sapbert

# Save results to CSV
python word_expander.py "macrophage" --embed sapbert --out results.csv

# Other available models: biomedbert, biosyn, scibert, pubmedbert
python word_expander.py "macrophage" --embed biomedbert --out results.csv
```

**Step 5 — Evaluate results with LLM judge**

```bash
# Embed + evaluate in one step
python eval_embeddings.py --query macrophage --embed sapbert --out judgments.csv

# Evaluate an existing results CSV
python eval_embeddings.py results.csv --query macrophage --out judgments.csv

# Batch evaluate multiple queries
python eval_embeddings.py --batch queries.csv --embed sapbert --out judgments.csv

# Compare two models (append second run to same file)
python eval_embeddings.py --query macrophage --embed sapbert    --out compare.csv
python eval_embeddings.py --query macrophage --embed biomedbert --out compare.csv --append
```

---

### Option C — With local biomedical BERT embeddings (SapBERT / BiomedBERT)

Runs the embedding model locally instead of via API. Faster for bulk queries
but requires ~2.5 GB disk space for PyTorch.

**Step 1 — Create a virtual environment (recommended)**

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

**Step 2 — Install dependencies**

```bash
# Minimum for CPU-only inference
pip install torch transformers

# For GPU acceleration (NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers
```

Disk space: ~2.5 GB for PyTorch + ~440 MB for SapBERT model (downloaded once,
cached in `~/.cache/huggingface`).

**Step 3 — Run with embedding model**

```bash
# SapBERT (best for medical synonym matching — recommended)
python search.py --embed sapbert "bamboo spine"

# Microsoft BiomedBERT
python search.py --embed biomedbert "OA"

# Top 10 results
python search.py --embed sapbert --top-k 10 "joint pain"
```

---

## Usage Reference

```
python search.py [QUERY] [OPTIONS]
```

| Command | Description |
|---|---|
| `python search.py` | Interactive shell |
| `python search.py "bamboo spine"` | Single term lookup |
| `python search.py --demo` | Full demo (all 30 concepts + expansion + fuzzy) |
| `python search.py --list` | List all concepts by category |
| `python search.py --stats` | DB statistics (concept count, surface form breakdown) |
| `python search.py --fuzzy spondy` | FTS5 prefix search (`spondy*`) |
| `python search.py --export synonyms.db` | Persist DB to disk file |
| `python search.py --embed sapbert "OA"` | Semantic search with SapBERT |
| `python search.py --embed biomedbert "joint pain"` | Semantic search with BiomedBERT |

### Interactive shell commands

Once in the shell (`python search.py`):

| Input | Action |
|---|---|
| `bamboo spine` | Lookup any term |
| `lookup bamboo spine` | Explicit lookup |
| `fuzzy spondy` | Fuzzy prefix search |
| `list` | List all concepts |
| `stats` | Show statistics |
| `quit` / `exit` / `q` | Exit |

---

## Available Embedding Models

| Key | HuggingFace ID | Best for |
|---|---|---|
| `sapbert` ⭐ | `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` | Synonym linking — trained on UMLS pairs |
| `biomedbert` | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | General biomedical NLP |
| `biosyn` | `NLP4Science/biosyn-biobert-bc5cdr` | Disease + chemical NER |
| `scibert` | `allenai/scibert_scivocab_uncased` | Scientific text (broad) |

> **Recommendation:** Start with `sapbert`. It was fine-tuned specifically to
> pull UMLS synonym pairs close together in vector space, making it the most
> accurate for resolving terminology mismatches like `"big toe pain"` →
> `gout` or `"bamboo spine"` → `ankylosing spondylitis`.

---

## Covered Diseases (30 concepts)

### 1. Degenerative Joint Disease
- Osteoarthritis (`OA`, `DJD`) — "wear and tear arthritis", "bone on bone"
- Chondromalacia Patellae (`CMP`) — "runner's knee"
- Degenerative Disc Disease (`DDD`) — "spondylosis", "disc disease"

### 2. Inflammatory Arthritis
- Rheumatoid Arthritis (`RA`)
- Psoriatic Arthritis (`PsA`) — "psoriasis arthritis"
- Ankylosing Spondylitis (`AS`) — "bamboo spine", "Bechterew disease"
- Axial Spondyloarthritis (`axSpA`, `nr-axSpA`)
- Reactive Arthritis (`ReA`) — "Reiter syndrome"
- Undifferentiated Inflammatory Arthritis (`UIA`)
- Juvenile Idiopathic Arthritis (`JIA`) — "Still's disease"

### 3. Crystal Arthritis
- Gout — "podagra", "uric acid arthritis", "big toe arthritis"
- Calcium Pyrophosphate Deposition Disease (`CPPD`) — "pseudogout"

### 4. Connective Tissue Diseases
- Systemic Lupus Erythematosus (`SLE`) — "lupus"
- Sjögren Syndrome (`SS`, `pSS`) — "dry eye syndrome", "sicca syndrome"
- Systemic Sclerosis (`SSc`) — "scleroderma", "CREST syndrome"
- Mixed Connective Tissue Disease (`MCTD`) — "Sharp syndrome"
- Undifferentiated Connective Tissue Disease (`UCTD`)

### 5. Soft Tissue & Chronic Pain
- Fibromyalgia (`FM`, `FMS`) — "fibro", "fibrositis"
- Myofascial Pain Syndrome (`MPS`) — "trigger point pain"
- Bursitis — "trochanteric bursitis", "shoulder bursitis"
- Tendinitis — "tennis elbow", "golfer's elbow", "tendinopathy"
- Polymyalgia Rheumatica (`PMR`) — "morning stiffness disease"

### 6. Vasculitis
- Giant Cell Arteritis (`GCA`) — "temporal arteritis", "Horton disease"
- Granulomatosis with Polyangiitis (`GPA`) — "Wegener's granulomatosis"
- Polyarteritis Nodosa (`PAN`)

### 7. Muscle Inflammatory Diseases
- Dermatomyositis (`DM`)
- Polymyositis (`PM`)

### 8. Bone & Metabolic Disorders
- Osteoporosis (`OP`) — "brittle bone disease", "bone loss"

### 9. Other Rheumatologic Conditions
- Antiphospholipid Syndrome (`APS`) — "Hughes syndrome", "sticky blood syndrome"
- Behçet Disease (`BD`) — "Silk Road disease"

---

## Extending the Vocabulary

To add new terms, edit the `_ENTRIES` list in `search.py`:

```python
("your search key", SynonymEntry(
    formal="Official Disease Name",
    abbreviations=["ABB"],
    synonyms=["alternative name 1", "alternative name 2"],
    lay_terms=["common name", "patient-facing term"],
    related=["parent category", "related disease"],
)),
```

To import from UMLS MRCONSO.RRF (millions of terms), use the
`import_umls_mrconso()` method in `terminology_search/synonym_db.py`.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'anthropic'`**
Install with: `pip install anthropic`

**`ModuleNotFoundError: No module named 'dotenv'`**
Install with: `pip install python-dotenv`

**HF API error 410 — endpoint no longer supported**
The script uses the current router URL (`router.huggingface.co`). If you see
this error, update `word_expander.py` line containing `router.huggingface.co`
to the latest HuggingFace endpoint shown in the error message.

**`Error calling HF API` / rate limited**
A free HuggingFace token is required for the Inference API. Get one at
`https://huggingface.co/settings/tokens` and add it to your `.env` file.

**`Error: Anthropic API key required`**
Add your key to `.env`: `ANTHROPIC_API_KEY=sk-ant-xxxx`
Get a key at `https://console.anthropic.com`.

**`ModuleNotFoundError: No module named 'torch'`**
Install with: `pip install torch transformers`

**`sqlite3.OperationalError: no such module: fts5`**
Your SQLite was compiled without FTS5 (rare). Fuzzy search will fall back
to exact matching. Upgrade Python or recompile SQLite with FTS5 enabled.

**Model download is slow**
SapBERT is ~440 MB. It downloads once and is cached in
`~/.cache/huggingface/hub`. Set `HF_HOME` env var to change the cache location.

**Out of memory on embedding**
Reduce batch size by editing `_load_embed_model` → `tokenizer(batch_size=8)`,
or use CPU mode explicitly: `CUDA_VISIBLE_DEVICES="" python search.py --embed sapbert "OA"`.
