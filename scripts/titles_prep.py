#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标题向量补录 · 数据准备（pubmed_titles）
stages（python3 titles_prep.py <stage>，stage = extract | freq | templates | all）:
  extract   16 进程扫 baseline XML → parsed/titles_raw.jsonl
            默认收录判据：PMID ∉ 摘要库（摘要库 = encoded/p2_half*.pmids.txt 合集）；
            --pmids-from FILE：改为 PMID ∈ 给定清单（给"只装副库"用户——清单用 ModelScope 卷
            附带的 pubmed_titles.pmids.txt，无需先建主库）
  freq      全量 MeSH 词频 → logs/mesh_top50.tsv + parsed/titles_mesh_freq.tsv
  templates S2 截取（Major 前 4 + 泛词过滤 + 干净池前 5）+ 双模板 → parsed/titles_TA.jsonl / titles_TB.jsonl
产物: logs/titles_prep_report.json（全部计数/断言/样本，含 md5）
"""
import gzip, json, os, re, sys, time, hashlib
import numpy as np
from multiprocessing import Pool
from xml.etree import ElementTree as ET
from collections import Counter

LT = os.environ.get("LITSEARCH_HOME", os.path.expanduser("~/litsearch"))
BASE = f"{LT}/pubmed/baseline"
PARSED = f"{LT}/parsed"
LOGS = f"{LT}/logs"
RAW = f"{PARSED}/titles_raw.jsonl"
TMPD = f"{PARSED}/.titles_tmp"
REPORT = f"{LOGS}/titles_prep_report.json"
# 2026-01 baseline 快照实测口径：全库 39,994,988 − 摘要库 28,337,072（两路径互验）
# 换用更新年度 baseline 时用环境变量覆盖，置 0 跳过该断言
EXPECTED = int(os.environ.get("TITLES_EXPECTED", 11_657_916))
YEAR_RE = re.compile(r"(1[89]\d\d|20\d\d)")

# ---------- BLK-v2 泛词黑名单（S2 第 2 步，2026-11-15 定稿）----------
# v1 来源: NLM check tags 惯例候选集；v2 新增: mesh_top50.tsv 全量词频过目（地理/物种/怀孕/年代/空泛方法词）
GENERIC = {
    "Humans", "Animals", "Male", "Female", "Adult", "Middle Aged", "Aged",
    "Aged, 80 and over", "Young Adult", "Adolescent", "Child", "Child, Preschool",
    "Infant", "Infant, Newborn", "Newborn", "English Abstract",
    "Retraction of Publication", "Publication Components", "Publication Formats",
    "Publication Types", "Support of Research",
    "United States", "United Kingdom", "Pregnancy", "Rats", "Mice", "Dogs",
    "Rabbits", "Cattle", "Time Factors", "Methods", "Research",
    "History, 20th Century", "History, 19th Century", "Age Factors",
}

_corpus = None   # fork 前由父进程填充（sorted int64 数组，COW 共享）
_include = False  # extract 判据：False=排除摘要库（默认），True=落在 --pmids-from 清单内

def in_corpus(pmid: int) -> bool:
    i = np.searchsorted(_corpus, pmid)
    return i < len(_corpus) and _corpus[i] == pmid

def get_year(e):
    # 年份优先级 PubDate/Year → MedlineDate（正则取年）→ ArticleDate
    # （ArticleDate 是出版社电子重发布日，对老记录会覆盖真实发表年，故殿后）
    y = e.find("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year")
    if y is not None and y.text:
        return y.text.strip()
    md = e.find("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate")
    if md is not None and md.text:
        m = YEAR_RE.match(md.text.strip())
        if m:
            return m.group(1)
    y2 = e.find("MedlineCitation/Article/ArticleDate/Year")
    if y2 is not None and y2.text:
        return y2.text.strip()
    return ""

def process(fn):
    st = {"total": 0, "extracted": 0, "empty_title": 0, "no_mesh": 0, "major_gt4": 0}
    seen = []
    out_path = f"{TMPD}/{fn}.extract.gz"
    with gzip.open(f"{BASE}/{fn}", "rt", encoding="utf-8", errors="ignore") as f, \
         gzip.open(out_path, "wt", encoding="utf-8") as out:
        for _, e in ET.iterparse(f, events=("end",)):
            if e.tag != "PubmedArticle":
                continue
            st["total"] += 1
            p = e.find("MedlineCitation/PMID")
            pmid = int(p.text) if p is not None and p.text else -1
            seen.append(pmid)
            if in_corpus(pmid) == _include:  # 默认：∉摘要库才收；--pmids-from：∈清单才收
                t = e.find("MedlineCitation/Article/ArticleTitle")
                title = "".join(t.itertext()).strip() if t is not None else ""
                jt = e.find("MedlineCitation/Article/Journal/Title")
                if jt is None or not (jt.text or "").strip():
                    jt = e.find("MedlineCitation/Article/Journal/ISOAbbreviation")
                if jt is None or not (jt.text or "").strip():
                    jt = e.find("MedlineCitation/MedlineJournalInfo/MedlineTA")
                journal = (jt.text or "").strip() if jt is not None else ""
                pt = e.find("MedlineCitation/Article/PublicationTypeList/PublicationType")
                pubtype = (pt.text or "").strip() if pt is not None else ""
                fa = e.find("MedlineCitation/Article/AuthorList/Author/LastName")
                author = (fa.text or "").strip() if fa is not None else ""
                mesh = []
                for h in e.findall("MedlineCitation/MeshHeadingList/MeshHeading"):
                    d = h.find("DescriptorName")
                    if d is not None and d.text:
                        mesh.append([d.text.strip(), (d.get("MajorTopicYN") or "N")])
                if not title: st["empty_title"] += 1
                if not mesh: st["no_mesh"] += 1
                if sum(1 for _, f_ in mesh if f_ == "Y") > 4: st["major_gt4"] += 1
                out.write(json.dumps({"pmid": pmid, "title": title, "jt": journal,
                                      "yr": get_year(e), "pt": pubtype, "fa": author,
                                      "mesh": mesh}, ensure_ascii=False) + "\n")
                st["extracted"] += 1
            e.clear()
    return fn, st, np.array(seen, dtype=np.int64)

def stage_extract(pmf=None):
    global _corpus, _include
    os.makedirs(TMPD, exist_ok=True)
    t0 = time.time()
    if pmf:
        # 只装副库：以分发清单为准（模型卷附带 pubmed_titles.pmids.txt）
        corpus = np.unique(np.array(open(pmf).read().split(), dtype=np.int64))
        _include = True
        print(f"[extract] pmids-from={pmf} unique={len(corpus):,}（include 模式）", flush=True)
    else:
        # 完整自建：摘要库 PMID 集（encoded/p2_half{0,1}.pmids.txt = 语料行序→PMID）
        arrs = []
        for h in (0, 1):
            with open(f"{LT}/encoded/p2_half{h}.pmids.txt") as f:
                arrs.append(np.array(f.read().split(), dtype=np.int64))
        corpus = np.unique(np.concatenate(arrs))
        _include = False
    _corpus = corpus
    files = sorted(f for f in os.listdir(BASE) if f.endswith(".xml.gz"))
    print(f"[extract] {len(files)} baseline files, 16 procs...", flush=True)
    stats = {"total": 0, "extracted": 0, "empty_title": 0, "no_mesh": 0, "major_gt4": 0}
    seen_all = []
    done = 0
    with Pool(16) as pool:
        for fn, st, seen in pool.imap_unordered(process, files, chunksize=4):
            for k in stats: stats[k] += st[k]
            seen_all.append(seen)
            done += 1
            if done % 100 == 0:
                print(f"[extract] {done}/{len(files)} files, extracted={stats['extracted']:,}, {time.time()-t0:.0f}s", flush=True)
    # 合并（baseline 文件名序 = PMID 大致升序）
    seen_arr = np.unique(np.concatenate(seen_all))
    dup_all = int(len(np.concatenate(seen_all)) - len(seen_arr))
    with open(RAW, "w", encoding="utf-8") as out:
        for fn in files:
            with gzip.open(f"{TMPD}/{fn}.extract.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    out.write(line)
    # 提取出的 PMID（重扫一遍刚写的文件，顺带 count）
    ext_pmids = np.fromiter((int(json.loads(l)["pmid"]) for l in open(RAW, encoding="utf-8")), dtype=np.int64, count=stats["extracted"])
    ext_unique = np.unique(ext_pmids)
    dup_ext = int(len(ext_pmids) - len(ext_unique))
    n_ext = int(len(ext_pmids))
    # ---- 对账断言 ----
    if pmf:
        inter = int(np.isin(ext_unique, corpus).sum())
        checks = {
            "A_提取集⊆给定清单": {"value": inter, "unique_ext": len(ext_unique), "pass": inter == len(ext_unique)},
        }
    else:
        diff = np.setdiff1d(seen_arr, corpus)   # 全库 − 摘要库（集合差集实测）
        inter = int(np.isin(ext_unique, corpus).sum()) if len(ext_unique) else 0
        diff_n = int(len(diff))
        checks = {
            "A_互斥_提取集∩摘要库": {"value": inter, "pass": inter == 0},
            "B_集合差集实测": {"diff_count": diff_n, "expected": EXPECTED,
                              "dev_pct": round(100.0 * abs(diff_n - EXPECTED) / EXPECTED, 4),
                              "pass": (abs(diff_n - EXPECTED) / EXPECTED <= 0.0005) if EXPECTED > 0 else "skipped"},
            "B2_提取数=差集数": {"extracted": n_ext, "diff": diff_n, "pass": n_ext == diff_n},
        }
    report = {"stage": "extract", "mode": "pmids_from" if pmf else "exclude_corpus",
              "elapsed_s": round(time.time() - t0, 1),
              "corpus_unique": int(len(corpus)), "all_xml_unique": int(len(seen_arr)),
              "all_xml_dup_records": dup_all, "extracted_dup": dup_ext,
              "stats": stats, "checks": checks,
              "note": "合并序=baseline文件名序"}
    ok = all(c["pass"] is True or c["pass"] == "skipped" for c in checks.values())
    report["ALL_PASS"] = ok
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    if not ok:
        sys.exit("extract 断言未全过，停")
    md5 = hashlib.md5(open(RAW, "rb").read()).hexdigest()
    report["md5_titles_raw"] = md5
    json.dump(report, open(REPORT, "w"), ensure_ascii=False, indent=1)
    print(f"[extract] DONE {n_ext:,} rows, md5={md5}, {time.time()-t0:.0f}s", flush=True)

def stage_freq():
    t0 = time.time()
    cnt = Counter(); n_rec = 0; n_with_mesh = 0
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line); n_rec += 1
            if d["mesh"]: n_with_mesh += 1
            for name, _ in d["mesh"]:
                cnt[name] += 1
    top50 = cnt.most_common(50)
    with open(f"{LOGS}/mesh_top50.tsv", "w", encoding="utf-8") as f:
        f.write("rank\tterm\tcount\n")
        for i, (term, c) in enumerate(top50, 1):
            f.write(f"{i}\t{term}\t{c}\n")
    with open(f"{PARSED}/titles_mesh_freq.tsv", "w", encoding="utf-8") as f:
        f.write("term\tcount\n")
        for term, c in cnt.most_common():
            f.write(f"{term}\t{c}\n")
    rep = json.load(open(REPORT)); rep["freq"] = {
        "n_records": n_rec, "n_with_mesh": n_with_mesh,
        "pct_with_mesh": round(100.0 * n_with_mesh / n_rec, 2),
        "unique_terms": len(cnt), "elapsed_s": round(time.time() - t0, 1)}
    json.dump(rep, open(REPORT, "w"), ensure_ascii=False, indent=1)
    print(f"[freq] DONE {len(cnt)} unique terms, with_mesh={n_with_mesh}/{n_rec} ({rep['freq']['pct_with_mesh']}%)", flush=True)

def s2(mesh):
    majors_all = [m for m, f_ in mesh if f_ == "Y"]
    majors = majors_all[:4]
    pool_ = [m for m, f_ in mesh if f_ != "Y" and m not in GENERIC]
    minors = pool_[:5]
    return majors, minors

def render(row, maj, mins, template):
    title = row["title"].rstrip(".")
    meta_seg = []
    jy = " ".join(x for x in (row["jt"], row["yr"]) if x)
    if jy: meta_seg.append(jy)
    if row["pt"]: meta_seg.append(row["pt"])
    if row["fa"]: meta_seg.append(f"Authors: {row['fa']} et al")
    meta = ". ".join(meta_seg) + "." if meta_seg else ""
    if template == "A":
        head = (title + ". " + meta).strip() if title else meta
    else:
        head = (meta + " " + title + ".").strip() if title else meta
    lines = [head]
    if maj: lines.append("Major topics: " + "; ".join(maj) + ".")
    if mins: lines.append("Topics: " + "; ".join(mins) + ".")
    content = "\n".join(lines).strip()
    return content if content else "No metadata available."  # 防空文本跳行错位

def stage_templates():
    t0 = time.time()
    stats = {"n": 0, "no_mesh": 0, "major_gt4": 0, "empty_title": 0, "generic_filtered_total": 0}
    samples = []
    with open(RAW, encoding="utf-8") as f, \
         open(f"{PARSED}/titles_TA.jsonl", "w", encoding="utf-8") as fa, \
         open(f"{PARSED}/titles_TB.jsonl", "w", encoding="utf-8") as fb:
        for line in f:
            d = json.loads(line)
            maj, mins = s2(d["mesh"])
            if not d["mesh"]: stats["no_mesh"] += 1
            if sum(1 for _, x in d["mesh"] if x == "Y") > 4: stats["major_gt4"] += 1
            if not d["title"]: stats["empty_title"] += 1
            stats["generic_filtered_total"] += sum(1 for m, x in d["mesh"] if x != "Y" and m in GENERIC)
            rec = {"pmid": d["pmid"], "jt": d["jt"], "yr": d["yr"], "pt": d["pt"],
                   "maj": maj, "min": mins}
            if not d["title"]: rec["note"] = "no_title"
            rec["content"] = render(d, maj, mins, "A"); fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rec2 = dict(rec); rec2["content"] = render(d, maj, mins, "B"); fb.write(json.dumps(rec2, ensure_ascii=False) + "\n")
            stats["n"] += 1
            if len(samples) < 3 and d["mesh"] and d["title"] and stats["n"] % 3000000 == 1:
                samples.append({"pmid": d["pmid"], "TA": rec["content"], "TB": rec2["content"]})
    rep = json.load(open(REPORT))
    rep["templates"] = {**stats, "blk_version": "BLK-v2", "generic_n_words": len(GENERIC),
                        "elapsed_s": round(time.time() - t0, 1), "samples": samples}
    json.dump(rep, open(REPORT, "w"), ensure_ascii=False, indent=1)
    print(f"[templates] DONE n={stats['n']:,} no_mesh={stats['no_mesh']:,} major_gt4={stats['major_gt4']:,}", flush=True)

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    pmf = sys.argv[sys.argv.index("--pmids-from") + 1] if "--pmids-from" in sys.argv else None
    if stage in ("extract", "all"): stage_extract(pmf)
    if stage in ("freq", "all"): stage_freq()
    if stage in ("templates", "all"): stage_templates()
