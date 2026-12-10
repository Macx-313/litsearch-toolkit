#!/bin/bash
# 语义检索客户端入口：先起 scripts/litsearch_query_server.py(:8004)，再 bash litsearch.sh "查询词" [N] [--exact]
#   默认双路（摘要库主块 + 标题库 [T] 补充块）；只装主库时自动单路；--exact 仅标题库
exec python3 "$(dirname "$0")/litsearch.py" "$@"
