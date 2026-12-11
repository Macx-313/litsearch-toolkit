# 快速开始（中文版）

## 这是什么
一套完整管线，让你在自有硬件上构建覆盖 **PubMed 全量 4000 万篇**（39,994,988 = 100%）的本地语义检索系统。
两个库一个客户端：主库 2833 万篇摘要 + 副库 1166 万条无摘要老题录（标题 + 期刊/年代/类型/一作/MeSH 主题词拼合编码）。
中文自然语言提问 → 4 秒返回 PMID + 标题 + 相关度分。

## 硬件要求
- 编码阶段（自建全库才需要）：2× GPU（48GB+ 显存/卡），主库约 4.5 天 + 副库约 13 小时
- 服务阶段内存（口径：x4 量化码 ~116GB 主库 + ~48GB 副库，文件映射 + 系统缓存驻留；实测 188GB 内存机进程稳态 RSS ~45 GiB）：**推荐 128GB+（仅主库）/ 192GB+（双库）**；低配（如 64GB）可跑但延迟升高
- 无 GPU 也可检索（CPU 编码 1-4s/查询）
- 磁盘：全库 ≥2TB NVMe；**只装副库入门 ~300GB 即可**（卷 246GB + 文本层）
- 只装预建库（ModelScope 下载）全程零 GPU

## 数据前提
PubMed baseline 是 NLM 官方免费数据（需署名、不得暗示 NLM 背书）。
本工具包**不含**任何数据——你需要自行从官方下载。

## 五步建库（主库，从零自建）
1. 下载 PubMed baseline（51GB，1334 个文件）→ `pubmed/baseline/`
2. 解析 → `parse_all_runner.sh`（16 路并行，~20 分钟）
3. 编码 → `litsearch_b_window.sh "bash master_p2.sh"`（DP2 双卡，~4.5 天）
4. 建库 → `build_p2.py`（含强制对账，~9 小时 gRPC）
5. 部署查询 → `litsearch_query_server.py`(:8004) + `litsearch.sh`

## 副库（标题库）三种装法
- **入门**：只装副库——ModelScope 下载 `Macx313/litsearch-pubmed-titles`（246GB，5 卷 tar + pmids 清单 + MD5），
  `cat pubmed_titles_qdrant.tar.part-* | tar -x -C <qdrant_storage>/collections/` 恢复，
  ⚠️ **必须解到 `collections/` 下**——包内根目录是 `pubmed_titles/`，解到 storage 根目录会得到空库且**不报错**（实测踩过），
  再 `titles_prep.py extract --pmids-from pubmed_titles.pmids.txt` + `build_titles_offset.py` 建文本层（零 GPU）
- **免编码双库**：主库预建索引（`Macx313/litsearch-pubmed-full`，550GB）+ 副库卷 + 两侧文本层
- **从零自建**：`titles_prep.py all` → `titles_shard.py` → 双卡 `titles_encode_worker.py` → `titles_build.py` → `build_titles_offset.py`（详见 README）

## 典型查询
```bash
bash litsearch.sh "急性硬膜下血肿快速自发缩小的病例报道" 20        # 双路：摘要库主块 + 标题库 [T] 补充块
bash litsearch.sh "machine learning mortality prediction intracerebral hemorrhage" 50
bash litsearch.sh "Formate assay in body fluids" 20 --exact     # 仅标题库（给标题找全文）
```
只装了主库时客户端自动降级单路；装上副库即自动双路。

## 已实测性能
| 指标 | 值 |
|---|---|
| 覆盖 | PubMed 全量 39,994,988 = 100%（主库 28,337,072 + 副库 11,657,916） |
| 已知项召回 @100（主库内目标） | 28/28 = 100% |
| 已知项召回 @100（31 目标全口径） | 90.3%（vs PubMed 关键词检索 51.6%，p<0.001） |
| 副库补录后已知项召回（16 种子跨双库） | 16/16（HNSW 索引与暴力精确双路验证一致） |
| 副库标题查询（G2，30 条已知项） | 80% @10 |
| 延迟 p50 | 281ms（默认）/ 32ms（快档） |
| 端到端单查询 | ~4s（含 CPU 编码） |
