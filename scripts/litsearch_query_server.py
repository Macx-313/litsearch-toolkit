#!/usr/bin/env python3
# 文献库查询编码服务（:8004）——与语料同模型 Qwen3-Embedding-8B（双侧同 model_id+dim）
# v2：双 instruction——
#   前缀 A（摘要库）：from encode_queries import INSTR 源码引用（禁手抄——评测基线绑定该精确串）
#   前缀 B（标题库）：本文件为权威定义处；与 A 的差异仅 "abstracts" → "papers (title-level records)"，
#                     两处必须字节级一致
# 接口：POST /embed {"texts": [...], "flavors": ["abstract"|"title", ...]} -> {"vectors": [...], "dim": N}
#   flavors 缺省=全部 abstract（旧客户端零改动兼容）；文本已带 "Instruct:" 前缀则原样通过
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encode_queries import INSTR as INSTR_ABSTRACT

INSTR_TITLE = "Instruct: Given a biomedical research question, retrieve relevant papers (title-level records)\nQuery: "

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = None
DIM = 0
MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
FLAVORS = {"abstract": INSTR_ABSTRACT, "title": INSTR_TITLE}

def get_model():
    global MODEL, DIM
    if MODEL is None:
        print("[litq] loading " + MODEL_NAME + " (CPU, fp32)...", flush=True)
        MODEL = __import__("sentence_transformers").SentenceTransformer(MODEL_NAME, device="cpu")
        MODEL.max_seq_length = 512
        DIM = MODEL.get_embedding_dimension()
        print(f"[litq] ready dim={DIM} model={MODEL_NAME}", flush=True)
    return MODEL

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "ok": MODEL is not None, "dim": DIM, "model": MODEL_NAME,
                "flavors": {"abstract": INSTR_ABSTRACT.split("\n")[0], "title": INSTR_TITLE.split("\n")[0]},
            }).encode())
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        if self.path != "/embed":
            self.send_response(404); self.end_headers(); return
        n = int(self.headers.get("Content-Length", 0))
        d = json.loads(self.rfile.read(n))
        texts = d.get("texts", [])
        flavors = d.get("flavors") or ["abstract"] * len(texts)
        if len(flavors) != len(texts):
            self.send_response(400); self.end_headers()
            self.wfile.write(b'{"error": "flavors length != texts length"}')
            return
        # 查询侧带 instruction（文档侧免）；已带前缀的文本原样通过（旧行为保留）
        prep = [t if t.startswith("Instruct:") else FLAVORS.get(fl, INSTR_ABSTRACT) + t
                for t, fl in zip(texts, flavors)]
        m = get_model()
        v = m.encode(prep, batch_size=8, normalize_embeddings=True,
                     convert_to_numpy=True).astype("float32")
        out = json.dumps({"vectors": v.tolist(), "dim": DIM}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    get_model()  # 启动即加载
    ThreadingHTTPServer(("0.0.0.0", 8004), H).serve_forever()
