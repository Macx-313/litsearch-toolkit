#!/usr/bin/env python3
# 标题库 PMID→字节偏移索引：扫 titles_raw.jsonl 一遍建 SQLite（模式同 build_offset_index.py）
# 供 litsearch 客户端毫秒级取标题显示（pubmed_titles payload 刻意不含标题文本）
import json, os, sqlite3, time

LT = os.environ.get("LITSEARCH_HOME", os.path.expanduser("~/litsearch"))
SRC = f"{LT}/parsed/titles_raw.jsonl"
DB = f"{LT}/parsed/titles_offset.db"

def build():
    if os.path.exists(DB):
        os.remove(DB)
    con = sqlite3.connect(DB)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("CREATE TABLE loc (pmid INTEGER PRIMARY KEY, off INTEGER)")
    t0, n, batch = time.time(), 0, []
    with open(SRC, "rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            batch.append((json.loads(line)["pmid"], off))
            n += 1
            if len(batch) >= 500000:
                con.executemany("INSERT OR REPLACE INTO loc VALUES (?,?)", batch)
                batch = []
                print(f"  {n} rows ({time.time()-t0:.0f}s)", flush=True)
    if batch:
        con.executemany("INSERT OR REPLACE INTO loc VALUES (?,?)", batch)
    con.commit()
    cnt = con.execute("SELECT COUNT(*) FROM loc").fetchone()[0]
    con.close()
    print(f"DONE rows={cnt} (scanned {n}) db_size={os.path.getsize(DB)/1e9:.2f}GB elapsed={time.time()-t0:.0f}s", flush=True)
    assert cnt == n, f"行数不符 {cnt} vs {n}"

if __name__ == "__main__":
    build()
