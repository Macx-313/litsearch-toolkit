#!/usr/bin/env python3
# 文献语义检索客户端：litsearch "查询词" [N] —— :8004 编码 → Qdrant pubmed_full → 偏移索引取题录
# 依赖：scripts/litsearch_query_server.py 已在 :8004 运行；Qdrant 已在 :6333 运行且 pubmed_full 就绪
import json, os, sqlite3, sys, urllib.request

LT = os.environ.get("LITSEARCH_HOME", os.path.expanduser("~/litsearch"))
Q = sys.argv[1] if len(sys.argv) > 1 else None
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
if not Q:
    sys.exit('用法: litsearch "查询词" [N]')

req = urllib.request.Request("http://localhost:8004/embed",
    data=json.dumps({"texts": [Q]}).encode(), headers={"Content-Type": "application/json"})
d = json.loads(urllib.request.urlopen(req, timeout=120).read())
import numpy as np
v = np.array(d["vectors"][0], dtype=np.float32)

from qdrant_client import QdrantClient
QD = QdrantClient(url="http://localhost:6333", prefer_grpc=True, timeout=120)
r = QD.query_points("pubmed_full", query=v.tolist(), limit=N).points

con = sqlite3.connect(f"file:{LT}/parsed/pmid_offset.db?mode=ro", uri=True)
f = open(f"{LT}/parsed/full_corpus.jsonl", "rb")
print(f"[dim={d.get('dim')} n_hits={len(r)}] 查询: {Q[:60]}")
for i, p in enumerate(r, 1):
    row = con.execute("SELECT off FROM loc WHERE pmid=?", (int(p.payload["p"]),)).fetchone()
    title, year = "(题录缺失)", p.payload.get("y")
    if row:
        f.seek(row[0])
        dd = json.loads(f.readline())
        title = (dd.get("title") or "")[:110]
        year = dd.get("year") or dd.get("y")
    print(f"{i:3}. [{p.score:.4f}] PMID {p.payload['p']} ({year}) {title}")
f.close()
