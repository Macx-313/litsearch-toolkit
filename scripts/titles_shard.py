#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标题库编码前分片：把 titles_TA.jsonl 按字节均衡切成 N 个连续分片（shard_XXXX.jsonl），
并生成双卡任务清单 list_g0.json（偶数片）/ list_g1.json（奇数片）。
分片必须是"连续行区间"（不可轮转打散）——建库的向量点 ID 按 分片序×行序 全局递增，
titles_TA.jsonl 的行序 = 全局 ID = ModelScope 卷 pubmed_titles.pmids.txt 的行序，三者在序。
用法: python3 titles_shard.py [--nshards 24]
"""
import json, os, sys

LT = os.environ.get("LITSEARCH_HOME", os.path.expanduser("~/litsearch"))
SRC = f"{LT}/parsed/titles_TA.jsonl"
OUT = f"{LT}/parsed/titles_shards"

def main():
    n = 24
    if "--nshards" in sys.argv:
        n = int(sys.argv[sys.argv.index("--nshards") + 1])
    os.makedirs(OUT, exist_ok=True)
    total = os.path.getsize(SRC)
    target = total / n
    print(f"[shard] {SRC} {total/1e9:.2f}GB -> {n} shards (~{target/1e6:.0f}MB each)", flush=True)
    names = [f"shard_{k:04d}.jsonl" for k in range(n)]
    with open(SRC, encoding="utf-8") as f:
        k, acc = 0, 0
        fi = open(f"{OUT}/{names[0]}", "w", encoding="utf-8")
        for line in f:
            fi.write(line)
            acc += len(line.encode("utf-8"))
            if acc >= target and k < n - 1:
                fi.close()
                print(f"  {names[k]} {acc/1e6:.0f}MB", flush=True)
                k += 1
                fi = open(f"{OUT}/{names[k]}", "w", encoding="utf-8")
                acc = 0
        fi.close()
        if k < n - 1:
            sys.exit(f"[shard] !! 输入不足 {n} 片，实得 {k+1} 片——调小 --nshards")
    g0 = [x for i, x in enumerate(names) if i % 2 == 0]
    g1 = [x for i, x in enumerate(names) if i % 2 == 1]
    json.dump(g0, open(f"{OUT}/list_g0.json", "w"))
    json.dump(g1, open(f"{OUT}/list_g1.json", "w"))
    print(f"[shard] DONE {len(names)} shards + list_g0/g1.json", flush=True)

if __name__ == "__main__":
    main()
