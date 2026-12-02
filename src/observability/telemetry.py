"""
src/observability/telemetry.py — Registro de cada pergunta respondida (traces).

Uma linha por pergunta, com colunas planas para o monitor agregar com SQL:
  - o quê     : pergunta, pergunta usada na busca, início da resposta
  - com o quê : modelo do LLM, embedding, chunker, reranker/HyDE/multi-query, histórico
  - quanto    : tempo de cada etapa (t_*), tokens, candidatos, documentos
  - qualidade : sinais sem LLM (não encontrei, citação, citação inválida, truncada)
                e scores da busca (melhor score vetorial/RRF/reranker)
  - erro      : mensagem, quando a pergunta falhou

A avaliação do usuário (👍/👎) NÃO fica aqui: fica na mensagem da conversa
(app/conversations.py) e é ligada ao trace por `message_id`.

SQLite em modo WAL: o app de chat grava enquanto o monitor lê.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# ttft = da pergunta ao 1º pedaço da resposta (o que o usuário espera); llm_ttft = só a espera do LLM
STAGES = ["condense", "expansion", "dense", "bm25", "fusion", "rerank", "parent", "llm_ttft", "ttft", "generation", "total"]

COLUMNS = {
    "created_at": "TEXT NOT NULL",
    "origin": "TEXT",              # "chat" (app web) — deixa espaço para outras origens
    "conversation_id": "TEXT",
    "message_id": "INTEGER",       # mensagem do assistente em conversations.db
    "question": "TEXT",
    "search_query": "TEXT",
    "answer_preview": "TEXT",
    "llm_backend": "TEXT",
    "llm_model": "TEXT",
    "embedding_model": "TEXT",
    "chunker": "TEXT",
    "rerank": "INTEGER",
    "hyde": "INTEGER",
    "multi_query": "INTEGER",
    "history_turns": "INTEGER",
    "candidates": "INTEGER",
    "num_docs": "INTEGER",
    "top_score": "REAL",           # melhor score de similaridade vetorial entre os docs entregues
    "top_rrf": "REAL",
    "top_rerank": "REAL",
    "not_found": "INTEGER",
    "has_citation": "INTEGER",
    "invalid_citations": "INTEGER",
    "cited_count": "INTEGER",
    "sources_count": "INTEGER",
    "citation_coverage": "REAL",
    "truncated": "INTEGER",
    "refused": "INTEGER",
    "cache_hit": "INTEGER",        # resposta servida do cache (sem busca nem LLM)
    "answer_chars": "INTEGER",
    "input_tokens": "INTEGER",
    "output_tokens": "INTEGER",
    "error": "TEXT",
    "sources_json": "TEXT",        # [{n, label, cited, score, rerank_score}] — para o detalhe no monitor
    **{f"t_{s}": "REAL" for s in STAGES},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TelemetryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode = WAL")
            cols = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
            db.execute(f"CREATE TABLE IF NOT EXISTS traces (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
            # Bancos criados por versões anteriores ganham as colunas novas
            existing = {r[1] for r in db.execute("PRAGMA table_info(traces)")}
            for name, kind in COLUMNS.items():
                if name not in existing:
                    db.execute(f"ALTER TABLE traces ADD COLUMN {name} {kind.replace(' NOT NULL', '')}")
            db.execute("CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at)")

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def record(self, **fields) -> int:
        """Grava um trace. Campos desconhecidos são ignorados; bool vira 0/1; listas/dicts viram JSON."""
        row = {"created_at": _now(), **fields}
        row = {
            k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else int(v) if isinstance(v, bool) else v)
            for k, v in row.items() if k in COLUMNS
        }
        names = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        with closing(self.connect()) as db, db:
            return db.execute(f"INSERT INTO traces ({names}) VALUES ({marks})", row).lastrowid


def trace_from_result(result: dict, signals: dict) -> dict:
    """Campos de um trace a partir do resultado de RAGPipeline.ask + answer_signals."""
    docs = result["retrieval"]["docs"]
    by_id = {d.get("id"): d for d in docs}
    cited = {s["n"] for s in result["cited"]}
    usage = result.get("usage") or {}
    best = lambda key: max((d[key] for d in docs if d.get(key) is not None), default=None)
    return {
        "search_query": result.get("search_query"),
        "answer_preview": result["answer"][:300],
        "llm_model": result.get("model"),
        "candidates": result["retrieval"].get("candidates"),
        "num_docs": len(docs),
        "top_score": best("score"),
        "top_rrf": best("rrf_score"),
        "top_rerank": best("rerank_score"),
        "answer_chars": len(result["answer"]),
        "cache_hit": bool(result.get("cache_hit")),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "sources_json": [
            {"n": s["n"], "label": s["label"], "cited": s["n"] in cited,
             "score": by_id.get(s["id"], {}).get("score"),
             "rerank_score": by_id.get(s["id"], {}).get("rerank_score")}
            for s in result["sources"]
        ],
        **signals,
        **{f"t_{k}": v for k, v in result.get("timings", {}).items() if k in STAGES},
    }
