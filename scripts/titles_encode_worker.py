#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标题库全量编码 worker（GPU 容器内，T-A 模板）
一次引擎装载跑完指定分片列表；断点=已完成片（行数吻合）跳过。
用法: python3 titles_encode_worker.py <list.json> <in_dir> <out_dir> <gpu_tag>
输出: <out_dir>/part_XXXX.npy (fp32) + part_XXXX.pmids.txt + progress_g<gpu_tag>.json
文档侧免 instruction 前缀（Qwen3-Embedding 设计，encode_corpus 同纪律）。
"""
import json, os, sys, time
import numpy as np
from vllm import LLM
from transformers import AutoTokenizer

LIST, IN_DIR, OUT_DIR, GTAG = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MODEL = "Qwen/Qwen3-Embedding-8B"

llm = LLM(model=MODEL, runner="pooling", max_model_len=1024,
          gpu_memory_utilization=0.92, tensor_parallel_size=1)
tok = AutoTokenizer.from_pretrained(MODEL)
os.makedirs(OUT_DIR, exist_ok=True)
prog_path = f"{OUT_DIR}/progress_g{GTAG}.json"
prog = {"gpu": GTAG, "shards": []}
if os.path.exists(prog_path):
    prog = json.load(open(prog_path))

shards = json.load(open(LIST))
for shard in shards:
    part = shard.replace("shard_", "part_").replace(".jsonl", "")
    npy = f"{OUT_DIR}/{part}.npy"
    rows = [json.loads(l) for l in open(f"{IN_DIR}/{shard}", encoding="utf-8")]
    n = len(rows)
    if os.path.exists(npy):
        try:
            if np.load(npy, mmap_mode="r").shape[0] == n:
                print(f"[skip] {part} 已完成 {n} rows", flush=True)
                continue
        except Exception:
            pass
    texts = [r["content"] for r in rows]
    pmids = [str(r["pmid"]) for r in rows]
    print(f"[start] {part} {n} rows", flush=True)
    # 分块统计 token（整批 tokenize 可致宿主内存暴涨，分块 5000）
    ntok = 0
    for k in range(0, len(texts), 5000):
        ntok += sum(len(ids) for ids in tok(texts[k:k+5000], add_special_tokens=False)["input_ids"])
    t0 = time.time()
    out = llm.embed(texts, use_tqdm=False)
    vecs = np.array([o.outputs.embedding for o in out], dtype=np.float32)
    del out
    dt = time.time() - t0
    np.save(npy, vecs)
    open(f"{OUT_DIR}/{part}.pmids.txt", "w").write("\n".join(pmids) + "\n")
    rec = {"part": part, "rows": n, "tokens": ntok, "elapsed_s": round(dt, 1),
           "docs_per_s": round(n / dt, 2), "ts": time.strftime("%F %T")}
    prog["shards"].append(rec)
    del texts, pmids, rows, vecs
    json.dump(prog, open(prog_path, "w"), ensure_ascii=False, indent=1)
    print(f"[done] {part} {n} rows {ntok} tok {rec['docs_per_s']} docs/s ({dt:.0f}s)", flush=True)

done_rows = sum(s["rows"] for s in prog["shards"])
print(f"[worker-g{GTAG}] ALL DONE: {len(prog['shards'])} shards, {done_rows} rows", flush=True)
