# PubMed Semantic Search Toolkit

A complete pipeline for building a local semantic search engine over the **entire PubMed (40.0M records, 100% coverage)** using the open-source Qwen3-Embedding-8B model. Query in natural language (Chinese or English), get back relevant PMIDs in milliseconds.

Two collections, one client:
- **pubmed_full** — 28,337,072 abstracts (records with abstracts; the semantic workhorse)
- **pubmed_titles** — 11,657,916 title-only records (older records without abstracts, enriched with journal/year/type/first-author/MeSH terms before encoding)

## Where the data is

This repo is **code only**. The prebuilt vector indexes are on ModelScope:

| Dataset | Contents | Size |
|---|---|---|
| [litsearch-pubmed-full](https://modelscope.cn/datasets/Macx313/litsearch-pubmed-full) | 28,337,072 abstract vectors | 589 GB (550 GiB) |
| [litsearch-pubmed-titles](https://modelscope.cn/datasets/Macx313/litsearch-pubmed-titles) | 11,657,916 title-only vectors | 246 GB (229 GiB) |

Together they cover **39,994,988 = 100%** of the PubMed 2026-01 baseline. The two libraries are disjoint — download either, or both for full coverage. Each ships with `CHECKSUMS.md5`; verify before use.

Text layer (titles/abstracts) is **not** included for licensing reasons — rebuild it from the NLM baseline with `scripts/parse_all.py` (titles library: `scripts/titles_prep.py`).

## Performance (measured, independently verified)

Evaluation set: 31 known target papers (aSDH/sICH seeds), each described as 3 query variants (Chinese formal / Chinese colloquial / English technical) = 93 queries. Not a formal academic benchmark — it is an engineering self-check built from the author's own systematic-review seeds. See `eval/` for the full data.

| Metric | Value |
|---|---|
| Corpus | 28,337,072 abstracts + 11,657,916 title-only = 39,994,988 (PubMed 2026-01 baseline, 100% of records) |
| Model | Qwen3-Embedding-8B (Apache-2.0, 4096-dim) |
| Index | Qdrant x4 product quantization + HNSW. Quantized codes: ~116GB (pubmed_full, disk-measured 114GB ≈ theory 28,337,072×4KB) + ~48GB (pubmed_titles, theory). always_ram keeps them file-backed and OS-cached; measured steady-state process RSS ~45 GiB on a 188GB host (mmap lazy-loading) |
| Known-item recall@100 (in-corpus targets) | **28/28 = 100%** |
| Known-item recall@100 (all 31 targets incl. 3 title-only) | **28/31 ≈ 90.3%** (the 3 title-only targets are covered by pubmed_titles) |
| Known-item recall@100 after titles library added (dual-path, 16 seeds spanning both libs) | **16/16 = 100%** (verified by both HNSW index and brute-force exact scan) |
| Title-library queries (G2, 30 known-item title queries) | **80% recall@10** (exact per-query computation) |
| Keyword baseline, same 31 targets (PubMed relevance sort, top-100) | **16/31 = 51.6%** |
| Paired McNemar | b=12, c=0, **p = 0.0005** |
| Query latency (default) | ~281ms p50 |
| Query latency (fast mode) | ~32ms p50 |
| End-to-end single query | ~4s (including CPU encoding) |

The original 3 missed targets had no abstract in PubMed (title-only records) — not in the abstract corpus by design. That gap is what the titles library (v1.1) closes: queried together, the two libraries recover **30/31** system-level (the 16-seed dual-path check in the table above is 16/16).

## Architecture

```
PubMed Baseline XML (51GB, NLM official)
  ├─ parse_all.py (parallel, 16 workers)
  |    full_corpus.jsonl (40GB, 28.3M records)
  |    ↓ encode_corpus.py (Qwen3-Embedding-8B, DP2 dual-GPU)
  |    fp32 vectors (432GiB) + pmid lists
  |    ↓ build_p2.py (Qdrant gRPC upload + forced verification)
  |    → Qdrant pubmed_full (pq4 + HNSW, GREEN)
  └─ titles_prep.py (records NOT in abstract corpus)
       titles_raw.jsonl (11.7M records) → titles_TA.jsonl (enriched templates)
       ↓ titles_shard.py → titles_encode_worker.py (dual-GPU, ~13h)
       ↓ titles_build.py (batched upsert + verification)
       → Qdrant pubmed_titles (pq4 + HNSW, GREEN)
  ↑ query: litsearch.sh → :8004 encode (dual instruction prefixes) → :6333 search (both collections)
       → pmid_offset.db / titles_offset.db → titles
```

## Quick Start (reproduce from scratch)

### Prerequisites
- Linux server with 2× GPU (48GB+ VRAM each) for encoding
- Serving RAM (caliber: x4 quantized codes fully OS-cached): 128GB+ recommended for pubmed_full alone, 192GB+ for both libraries; lower-RAM hosts (e.g. 64GB) still work via mmap at higher latency
- Docker (for vLLM encoding container)
- Python 3.12+ with: `qdrant-client`, `fastembed`, `sentence-transformers`, `numpy`, `transformers`
- Qdrant 1.19+ (Docker container, data on large NVMe)

### Step 1: Download PubMed baseline (~51GB)
```bash
mkdir -p /data/pubmed/baseline
# List of files at https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/
# Download pubmed26n0001.xml.gz through pubmed26n1334.xml.gz
```

### Step 2: Parse to JSONL (16-way parallel, ~20 min)
```bash
python3 scripts/parse_all_runner.sh
# Output: parsed/full_corpus.jsonl (~40GB, 28.3M records)
```

### Step 3: Encode with Qwen3-Embedding-8B (DP2 dual-GPU, ~4.5 days)
```bash
# Split corpus in half, encode each half on one GPU
bash scripts/litsearch_b_window.sh "bash scripts/master_p2.sh"
# Output: encoded/p2_half0.npy + p2_half1.npy (432GiB total)
```

### Step 4: Build Qdrant index (~9h with gRPC)
```bash
python3 scripts/build_p2.py
# Includes forced verification: exact count must equal corpus count
```

### Step 5: Deploy query services
```bash
# Query encoder (CPU, always-on): scripts/litsearch_query_server.py → :8004
# Search client (dual-path by default; falls back to abstracts-only if titles library absent):
bash litsearch.sh "your query here" 20
# Title-only search (find full text for a title):
bash litsearch.sh "your query here" 20 --exact
```

### Optional: the titles library (v1.1) — three ways

**A. Starter: titles library only (~246GB download, zero GPU).** Download the pre-built Qdrant collection volumes from ModelScope (`Macx313/litsearch-pubmed-titles`), restore, build the text layer, query with `--exact`:
```bash
cat pubmed_titles_qdrant.tar.part-* | tar -x -C /path/to/qdrant_storage/collections/
# ⚠️ must extract under collections/ — the archive root is pubmed_titles/; extracting to the storage root
# silently yields an empty collection (measured pitfall)
python3 scripts/titles_prep.py extract --pmids-from pubmed_titles.pmids.txt   # text layer (needs NLM baseline)
python3 scripts/build_titles_offset.py
```

**B. Full dual-library, zero encoding.** Main library pre-built index (`Macx313/litsearch-pubmed-full`, ~550GB) + titles volumes above + both text layers. ~700GB disk; RAM per Prerequisites (192GB+ recommended, 64GB minimum at degraded latency).

**C. Build the titles library yourself (after Step 4 of the main pipeline).**
```bash
python3 scripts/titles_prep.py all          # extract + freq + templates (~1h)
python3 scripts/titles_shard.py             # 24 shards + dual-GPU lists
python3 scripts/titles_encode_worker.py list_g0.json parsed/titles_shards encoded/titles_vecs g0 &   # per GPU
python3 scripts/titles_encode_worker.py list_g1.json parsed/titles_shards encoded/titles_vecs g1 &
python3 scripts/titles_build.py             # upsert + verification gate
python3 scripts/build_titles_offset.py
```

## File Guide

| Category | Scripts | Purpose |
|---|---|---|
| **Data pipeline** | `parse_baseline.py` / `parse_all.py` / `parse_all_runner.sh` / `merge_subset.py` | XML → JSONL, MeSH filtering |
| **Titles pipeline** | `titles_prep.py` / `titles_shard.py` / `titles_encode_worker.py` / `titles_build.py` / `build_titles_offset.py` | Title-only records: extract → enrich → encode → build |
| **Encoding** | `encode_corpus.py` / `encode_queries.py` / `dl_models.py` | vLLM offline batch encoding, checkpointed |
| **Index build** | `build_p2.py` / `build_and_recall.py` / `rebuild_v2_hybrid.py` | Qdrant upload + verification + hybrid (dense+sparse) |
| **Query** | `litsearch_query_server.py` / `litsearch.py` / `litsearch.sh` | Standing encoder service (dual prefixes) + dual-path client |
| **Evaluation** | `final_eval_parallel.py` / `keyword_baseline.py` / `latency_anchor.py` | Known-item recall, latency benchmarks |
| **GPU orchestration** | `litsearch_b_window.sh` / `litsearch_b_patrol.sh` / `vllm_guard.sh` | Safe GPU windows with assertions + auto-restore |
| **Maintenance** | `build_offset_index.py` / `repair_p2.py` / `green_watch.sh` | PMID→offset index, point repair, optimization monitor |
| **MeSH expansion** | `expand_mesh.py` / `fetch_mesh_pmids.py` | MeSH subtree expansion for domain filtering |

## Key Design Decisions (documented in `docs/`)

- **Qwen3-Embedding-8B** selected as verified open-source SOTA (MTEB eng v2 75.22); Conan-v2 excluded (no weights), NV-Embed-v2 excluded (non-commercial license)
- **pq4 quantization** (4-bit product quantization): 100% recall retention at 1/8 memory; int8/pq8/pq16/pq32/binary all benchmarked
- **DP2 (data-parallel dual-GPU)** over TP2: 41 docs/s/card vs 20.8 docs/s TP2 — 2× speedup when model fits single card
- **Hybrid retrieval** (dense + BM25 sparse, RRF fusion) as default; bge-reranker-v2-m3 for re-ranking
- **Forced verification gate** after every bulk upload: exact count must equal expected, else abort (learned from a 4M-point loss incident)

## Pre-built downloads (optional, saves ~216 GPU·hours)

Everything below is on ModelScope, with per-volume MD5 checksums:

- **Main library — pre-built Qdrant index (~550GB, 11 volumes)**: `https://modelscope.cn/datasets/Macx313/litsearch-pubmed-full` — restore, point a Qdrant container at it, immediately searchable. Zero compute.
- **Titles library — pre-built Qdrant collection (~246GB, 5 volumes + pmids list)**: `https://modelscope.cn/datasets/Macx313/litsearch-pubmed-titles`

The raw fp32 vectors are **not** distributed. The pre-built index above is the supported path; if you need a different quantization scheme or a different vector DB, re-encode from the PubMed baseline (Step 3, ~4.5 days on 2×GPU).

Either way, you'll also need the text layer (titles/abstracts) for displaying search results — it is **not** distributed (publisher copyright); rebuild it from NLM:
1. Download PubMed baseline from NLM (~51GB, freely available)
2. Main library: `parse_all.py` + `build_offset_index.py` (~23 min total)
3. Titles library: `titles_prep.py extract --pmids-from pubmed_titles.pmids.txt` + `build_titles_offset.py`

See `DATA_SHARING.md` for legal basis, verification, and usage terms.
Distributed under Apache-2.0 (same as the embedding model), consistent with the SPECTER2 precedent (AllenAI, 120M paper embeddings).

## Documentation

- `docs/本地文献语义检索系统_整体规划_v1.3.md` — Full architecture & technology selection (with evidence)
- `docs/本地文献语义检索系统_全案收尾报告_v1.md` — Final delivery report (all metrics + incident archive)
- `eval/gold_queries_v93.tsv` — 93 evaluation queries (31 targets × 3 forms: Chinese / colloquial / English)
- `eval/title_bruteforce_eval.json` — anchor for the 16/16 dual-path and G2 numbers (brute-force exact vs HNSW)
- `eval/title_g2_ablation.json` — anchor for the 80% recall@10 title-query number (S2 enrichment ablation)

## License

- **Code**: Apache-2.0
- **Documentation**: CC BY 4.0
- **Data prerequisite**: PubMed baseline is freely available from NLM (attribution required, no NLM endorsement); Qwen3-Embedding-8B is Apache-2.0

## Known Limitations

- Title-only records have weaker semantic signal than abstracts (one title line vs ~250 words); they are enriched with journal/year/type/first-author/MeSH terms before encoding, and their scores are on a different scale — the client shows them in a separate `[T]` block, never merged with abstract scores
- Snapshot frozen at 2026-01 baseline; incremental updates not yet automated (NLM publishes daily update files; upserts are routine Qdrant operations)
- Query encoding on CPU takes 1-4s per query (GPU encoder requires stopping the production vLLM service)
- Chinese colloquial queries have ~29% @1 recall (semantic ceiling of the model); agent-layer query rewriting recommended

---

Built over 13 days (2026-09-25 to 2026-10-07) + 4 days for the titles library (2026-11-15 to 2026-11-18), with iterative independent review. All performance numbers are measured and reproducible from included scripts.
