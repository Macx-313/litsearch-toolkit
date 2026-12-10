#!/bin/bash
# 语义检索客户端入口：先起 scripts/litsearch_query_server.py(:8004)，再 bash litsearch.sh "查询词" [N]
exec python3 "$(dirname "$0")/litsearch.py" "$@"
