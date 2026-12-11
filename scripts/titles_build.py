#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标题库建库 pubmed_titles（build_p2 骨架）
- collection: 4096 DOT + pq4(X4, always_ram) + hnsw(m16, ef_construct=256) + optimizer(indexing_threshold=10000, max_optimization_threads=8) + on_disk_payload
- upsert: 批 8192，L2 归一化，ID=全量拼接序号（分片序×行序，与 titles_TA.jsonl 行序一致），payload 含 pmid
- 对账: exact count == 实际上传数 + 首/中/尾 ID payload 与源对齐
- 断点: --from-part N（片级粒度，重跑跳过已完成片）
输入: encoded/titles_vecs/part_XXXX.npy(+.pmids.txt)（titles_encode_worker.py 产物）
     + parsed/titles_shards/shard_XXXX.jsonl（titles_shard.py 产物，payload 源）
用法: python3 titles_build.py [--from-part N] --yes
      （--yes 必须显式给出：脚本会先删除同名 collection 再重建）
2026-01 快照实测: 24 片 11,657,916 点，~4h（含优化）
"""
import glob, json, os, sys, time
import numpy as np
from qdrant_client import QdrantClient, models

LT = os.environ.get("LITSEARCH_HOME", os.path.expanduser("~/litsearch"))
VEC = f"{LT}/encoded/titles_vecs"
SHD = f"{LT}/parsed/titles_shards"
B = 8192
QD = QdrantClient(url="http://localhost:6333", prefer_grpc=True, timeout=600)
COL = "pubmed_titles"

def payload_of(d):
    p = {"pmid": int(d["pmid"]), "src": "title"}
    if d.get("jt"): p["jt"] = d["jt"]
    if d.get("pt"): p["pt"] = d["pt"]
    y = str(d.get("yr") or "").strip()
    if y.isdigit() and len(y) == 4: p["yr"] = int(y)
    if d.get("maj"): p["maj"] = d["maj"]
    if d.get("min"): p["min"] = d["min"]
    if d.get("note"): p["note"] = d["note"]
    return p

def main():
    from_part = int(sys.argv[sys.argv.index("--from-part") + 1]) if "--from-part" in sys.argv else 0
    parts = sorted(glob.glob(f"{VEC}/part_*.npy"))
    n_parts = len(parts)
    if n_parts == 0:
        sys.exit(f"[build] {VEC} 下没有 part_*.npy——先跑 titles_encode_worker.py")
    row_counts = [sum(1 for _ in open(p.replace(".npy", ".pmids.txt"))) for p in parts]
    TOTAL = sum(row_counts)
    print(f"[build] {n_parts} parts, TOTAL={TOTAL:,}", flush=True)
    if "--yes" not in sys.argv and "-f" not in sys.argv:
        sys.exit(
            f"[build] 拒绝执行：本脚本会先删除已存在的 collection '{COL}' 再重建。\n"
            f"        请确认没有其他服务依赖该集合，确认后加 --yes 重跑。\n"
            f"        用法：python3 titles_build.py [--from-part N] --yes"
        )
    try:
        QD.delete_collection(COL)
        print(f"[build] 已删除旧 collection '{COL}'", flush=True)
    except Exception as e:
        print(f"[build] 无可删除的旧 collection（{type(e).__name__}）——直接新建", flush=True)
    QD.create_collection(
        COL,
        vectors_config=models.VectorParams(size=4096, distance=models.Distance.DOT,
            quantization_config=models.ProductQuantization(
                product=models.ProductQuantizationConfig(
                    compression=models.CompressionRatio.X4, always_ram=True))),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=256),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=10000, max_optimization_threads=8),
        on_disk_payload=True,
    )
    print(f"[build] collection {COL} created (ef256/pq4/threads8)", flush=True)
    gid, t0 = 0, time.time()
    for part in range(n_parts):
        nrows = row_counts[part]
        if part < from_part:
            gid += nrows
            continue
        vecs = np.load(f"{VEC}/part_{part:04d}.npy", mmap_mode="r")
        assert vecs.shape[0] == nrows
        lines = open(f"{SHD}/shard_{part:04d}.jsonl", encoding="utf-8").readlines()
        assert len(lines) == nrows
        base = gid
        for i in range(0, nrows, B):
            j = min(i + B, nrows)
            batch = np.asarray(vecs[i:j], dtype=np.float32)
            batch = batch / np.linalg.norm(batch, axis=1, keepdims=True)
            pts = []
            for k in range(i, j):
                d = json.loads(lines[k])
                pts.append(models.PointStruct(id=base + k, vector=batch[k - i].tolist(),
                                              payload=payload_of(d)))
            QD.upload_points(COL, points=pts, wait=True)
            if (i // B) % 100 == 0:
                el = time.time() - t0
                print(f"  part{part:04d} {j}/{nrows} gid={base+j} ({(base+j)/el:.0f}/s "
                      f"eta={(TOTAL-base-j)/max((base+j)/el,1)/3600:.1f}h)", flush=True)
        gid += nrows
        print(f"[build] part{part:04d} done, gid={gid} ({time.time()-t0:.0f}s)", flush=True)
    print(f"uploaded total_id={gid}", flush=True)
    time.sleep(120)
    cnt = QD.count(collection_name=COL, exact=True).count
    print(f"[verify] exact count={cnt} (expect {TOTAL}, 差={TOTAL-cnt})", flush=True)
    ok = cnt == TOTAL and gid == TOTAL
    # 首/中/尾 ID 与源 payload 对齐（读源行）
    def src_pmid_at(global_id):
        acc = 0
        for part in range(n_parts):
            nrows = row_counts[part]
            if global_id < acc + nrows:
                with open(f"{VEC}/part_{part:04d}.pmids.txt") as f:
                    for k, l in enumerate(f):
                        if acc + k == global_id:
                            return int(l)
            acc += nrows
    for gid_chk in [0, TOTAL // 2, TOTAL - 1]:
        try:
            r = QD.retrieve(collection_name=COL, ids=[gid_chk], with_payload=True)
            got = r[0].payload.get("pmid") if r else None
            want = src_pmid_at(gid_chk)
            print(f"[verify] id={gid_chk} -> pmid={got} (源={want}) {'OK' if got == want else '!!MISMATCH'}", flush=True)
            ok = ok and got == want
        except Exception as e:
            print(f"[verify] id={gid_chk} error: {e}", flush=True); ok = False
    os.makedirs(f"{LT}/logs", exist_ok=True)
    json.dump({"done": True, "verified": ok, "points": cnt, "total_id": gid,
               "ts": time.strftime("%F %T")},
              open(f"{LT}/logs/titles_build_done.json", "w"))
    print(f"[verify] {'ALL OK（yellow 优化期不阻塞查询）' if ok else '!!MISMATCH——人工核查'}", flush=True)

if __name__ == "__main__":
    main()
