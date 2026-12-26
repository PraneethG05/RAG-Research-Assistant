import time, os

t = time.time()


def log(msg):
    print(f"[{time.time()-t:5.1f}s] {msg}", flush=True)


log("loading reranker (first run may download ~1GB)...")
from retrieval.reranker import get_reranker

m = get_reranker()
log("reranker loaded")
print(
    m.predict(
        [
            [
                "how does self-rag retrieve",
                "Self-RAG retrieves on demand using reflection tokens.",
            ]
        ]
    ),
    flush=True,
)
log("rerank works")

log("calling Gemini...")
from generation.llm import chat

print(chat("Be brief.", "Say hello"), flush=True)
log("gemini works")
