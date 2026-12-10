#!/usr/bin/env python3
# 文献语义检索客户端 v2（双库版）
# 用法: litsearch "查询词" [N] [--exact]
#   默认：双路——摘要库 pubmed_full（主块）+ 标题库 pubmed_titles（[T] 补充块，独立 top-30，PMID 去重，分块不混排）
#   --exact：仅标题库（给标题找全文场景）
#   只装了主库（无 pubmed_titles / titles_offset.db）时自动降级为单路摘要检索
#   一次 /embed 请求携带双前缀（服务端单批前向）→ ThreadPool 并行两查 → 延迟落 logs/litsearch_latency.jsonl
import json, os, sqlite3, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

LT = os.environ.get("LITSEARCH_HOME", os.path.expanduser("~/litsearch"))
N_TITLE = 30  # 标题库独立截断（与摘要库分数不同标尺，不混排）

TITLES_DB = f"{LT}/parsed/titles_offset.db"
TITLES_RAW = f"{LT}/parsed/titles_raw.jsonl"
FULL_DB = f"{LT}/parsed/pmid_offset.db"
FULL_RAW = f"{LT}/parsed/full_corpus.jsonl"

def parse_args(argv):
    q, n, exact = None, 20, False
    rest = list(argv)
    if "--exact" in rest:
        exact = True; rest.remove("--exact")
    if rest: q = rest[0]
    if len(rest) > 1:
        try: n = int(rest[1])
        except ValueError: pass
    if not q:
        sys.exit('用法: litsearch "查询词" [N] [--exact]')
    return q, n, exact

def embed_pair(query, flavors):
    t0 = time.time()
    req = urllib.request.Request("http://localhost:8004/embed",
        data=json.dumps({"texts": [query] * len(flavors), "flavors": flavors}).encode(),
        headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=180).read())
    import numpy as np
    return d, [np.array(v, dtype=np.float32) for v in d["vectors"]], (time.time() - t0) * 1000

def show_block(points, con, fh, tag, seen):
    lines = []
    for i, p in enumerate(points, 1):
        pmid = p.payload.get("pmid", p.payload.get("p"))
        if pmid in seen:
            continue
        seen.add(pmid)
        title, year = "(题录缺失)", p.payload.get("yr") or p.payload.get("y")
        row = con.execute("SELECT off FROM loc WHERE pmid=?", (int(pmid),)).fetchone()
        if row:
            fh.seek(row[0])
            dd = json.loads(fh.readline())
            title = (dd.get("title") or "")[:110] or "(无标题)"
            year = dd.get("year") or dd.get("yr") or year
        lines.append(f"{i:3}. {tag}[{p.score:.4f}] PMID {pmid} ({year}) {title}")
    return lines

def server_v2():
    # v2 查询服务 /health 带 flavors 字段；v1 旧服务没有。
    # v1 服务会忽略 flavors 参数、把两条文本都按摘要前缀编码——标题路静默用错前缀，必须拦。
    try:
        h = json.loads(urllib.request.urlopen("http://localhost:8004/health", timeout=5).read())
        return "flavors" in h
    except Exception:
        return True  # 探测失败不阻塞（embed 调用自身会暴露连通问题）

def main():
    q, n, exact = parse_args(sys.argv[1:])
    from qdrant_client import QdrantClient
    QD = QdrantClient(url="http://localhost:6333", prefer_grpc=True, timeout=120)
    lat = {"q": q[:60]}
    titles_ok = os.path.exists(TITLES_DB) and os.path.exists(TITLES_RAW) and server_v2()
    if os.path.exists(TITLES_DB) and os.path.exists(TITLES_RAW) and not titles_ok:
        print("[i] 查询服务(:8004)为 v1 旧版（无双前缀）——本次仅摘要路。请更新 scripts/litsearch_query_server.py")
    if exact and not titles_ok:
        sys.exit("[!] --exact 需要 pubmed_titles（含 titles_offset.db/titles_raw.jsonl + v2 查询服务）——未检测到，先装副库")
    if exact:
        d, (vt,), t_enc = embed_pair(q, ["title"])
        t0 = time.time()
        rt = QD.query_points("pubmed_titles", query=vt.tolist(), limit=n).points
        lat.update(mode="exact", t_embed_ms=round(t_enc), t_title_ms=round((time.time() - t0) * 1000))
        con = sqlite3.connect(f"file:{TITLES_DB}?mode=ro", uri=True)
        fh = open(TITLES_RAW, "rb")
        print(f"[dim={d.get('dim')} n_hits={len(rt)} 标题库 exact] 查询: {q[:60]}")
        for l in show_block(rt, con, fh, "", set()):
            print(l)
        fh.close()
    else:
        flavors = ["abstract", "title"] if titles_ok else ["abstract"]
        d, vs, t_enc = embed_pair(q, flavors)
        if not titles_ok:
            print("[i] 未检测到标题库（pubmed_titles）——单路摘要检索。装副库后自动双路。")
            va = vs[0]
            t0 = time.time()
            ra = QD.query_points("pubmed_full", query=va.tolist(), limit=n).points
            lat.update(mode="abstract_only", t_embed_ms=round(t_enc), t_abs_ms=round((time.time() - t0) * 1000))
            rt = []
        else:
            va, vt = vs
            with ThreadPoolExecutor(2) as tp:
                fa = tp.submit(QD.query_points, "pubmed_full", query=va.tolist(), limit=n)
                ft = tp.submit(QD.query_points, "pubmed_titles", query=vt.tolist(), limit=N_TITLE)
                t0 = time.time()
                ra = fa.result().points; t_abs = (time.time() - t0) * 1000
                t0 = time.time()
                rt = ft.result().points; t_title = (time.time() - t0) * 1000
            lat.update(mode="dual", t_embed_ms=round(t_enc), t_abs_ms=round(t_abs), t_title_ms=round(t_title))
        con = sqlite3.connect(f"file:{FULL_DB}?mode=ro", uri=True)
        fh = open(FULL_RAW, "rb")
        print(f"[dim={d.get('dim')} 摘要={len(ra)} 标题={len(rt)}] 查询: {q[:60]}")
        print(f"== 摘要库 pubmed_full（{len(ra)}）==")
        seen = set()
        for l in show_block(ra, con, fh, "", seen):
            print(l)
        fh.close()
        if rt:
            con2 = sqlite3.connect(f"file:{TITLES_DB}?mode=ro", uri=True)
            fh2 = open(TITLES_RAW, "rb")
            lines = show_block(rt, con2, fh2, "[T] ", seen)
            print(f"== 标题库 pubmed_titles [T]（去重后 {len(lines)}，分数与上块不同标尺不可比）==")
            for l in lines:
                print(l)
            fh2.close()
    os.makedirs(f"{LT}/logs", exist_ok=True)
    with open(f"{LT}/logs/litsearch_latency.jsonl", "a") as f:
        f.write(json.dumps(lat, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
