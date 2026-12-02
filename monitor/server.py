"""
monitor/server.py — Painel de observabilidade do RAG.

  python monitor/server.py          → http://127.0.0.1:8767

Aplicação separada do chat: só LÊ o que o chat grava e dispara benchmarks.
Pode ficar aberta enquanto o chat roda.

  Fontes de dados
    data/telemetry.db      traces de cada pergunta (gravados por app/server.py)
    data/conversations.db  avaliações 👍/👎 e comentários (ligados ao trace por message_id)
    eval/results/*.json    execuções do benchmark (scripts/evaluate.py)

  Endpoints
    GET  /api/overview?days=N          KPIs, série diária e tempo médio por etapa
    GET  /api/ranking?days=N           configurações (modelo + índice + opções) comparadas
    GET  /api/traces?days=N&filter=…   perguntas recentes (filtro: down, up, not_found, error, no_citation)
    GET  /api/traces/{id}              uma pergunta em detalhe
    GET  /api/benchmarks               execuções do benchmark (resumo)
    GET  /api/benchmarks/result/{name} uma execução com as perguntas
    POST /api/benchmarks/run           roda o benchmark num processo separado
    GET  /api/benchmarks/job           progresso do benchmark em andamento
    POST /api/benchmarks/job/cancel    interrompe
    GET  /api/options                  opções do formulário de benchmark
    GET  /api/health                   chat, Ollama, bancos e índices
"""

import json
import os
import sqlite3
import subprocess
import sys
import threading
import urllib.request
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
from src.evaluation.metrics import percentile, quality_score
from src.observability.telemetry import STAGES, TelemetryStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_DIR = ROOT / "eval" / "results"
GOLDEN = ROOT / "eval" / "golden_set.json"
TELEMETRY_DB = config.DATA_DIR / "telemetry.db"
CONVERSATIONS_DB = config.DATA_DIR / "conversations.db"
CHAT_URL = os.getenv("RAG_CHAT_URL", "http://127.0.0.1:8765")

app = FastAPI(title="RAG Monitor")
TelemetryStore(TELEMETRY_DB)  # garante que o banco e a tabela existem mesmo sem nenhuma pergunta ainda


# ─────────────────────────────────────────────────────────────
# LEITURA DOS TRACES
# ─────────────────────────────────────────────────────────────

def connect() -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{TELEMETRY_DB}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    if CONVERSATIONS_DB.exists():
        db.execute("ATTACH DATABASE ? AS conv", (f"file:{CONVERSATIONS_DB}?mode=ro",))
    return db


def _has_ratings(db) -> bool:
    try:
        cols = {r[1] for r in db.execute("PRAGMA conv.table_info(messages)")}
    except sqlite3.OperationalError:
        return False
    return "rating" in cols


def load_traces(days: int | None, where: str = "", params: tuple = (), limit: int | None = None) -> list[dict]:
    """Traces do período, já com a avaliação (rating/comentário) da resposta correspondente."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds") if days else ""
    with closing(connect()) as db:
        rating = "m.rating, m.rating_comment" if _has_ratings(db) else "NULL AS rating, NULL AS rating_comment"
        join = "LEFT JOIN conv.messages m ON m.id = t.message_id" if _has_ratings(db) else ""
        sql = (f"SELECT t.*, {rating} FROM traces t {join} WHERE t.created_at >= ? {where} "
               f"ORDER BY t.created_at DESC {'LIMIT ' + str(int(limit)) if limit else ''}")
        return [dict(r) for r in db.execute(sql, (cutoff, *params))]


def _rate(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return sum(1 for v in values if v) / len(values) if values else None


def summarize(rows: list[dict]) -> dict:
    """KPIs de um conjunto de traces. Taxas de qualidade só contam perguntas sem erro."""
    ok = [r for r in rows if not r["error"]]
    answered = [r for r in ok if not r["not_found"]]
    up = sum(1 for r in rows if r["rating"] == 1)
    down = sum(1 for r in rows if r["rating"] == -1)
    totals = [r["t_total"] for r in ok]
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "error_rate": (len(rows) - len(ok)) / len(rows) if rows else None,
        "not_found_rate": _rate(ok, "not_found"),
        # Citação só faz sentido em quem respondeu (dizer "não encontrei" não cita nada)
        "citation_rate": _rate(answered, "has_citation"),
        "invalid_citation_rate": (sum(1 for r in answered if (r["invalid_citations"] or 0) > 0) / len(answered)) if answered else None,
        "truncated_rate": _rate(ok, "truncated"),
        "cache_hit_rate": _rate(ok, "cache_hit"),
        "rated": up + down,
        "up": up,
        "down": down,
        "satisfaction": up / (up + down) if up + down else None,
        "latency_p50": percentile(totals, 50),
        "latency_p95": percentile(totals, 95),
        "ttft_p50": percentile([r["t_ttft"] for r in ok], 50),
        "ttft_p95": percentile([r["t_ttft"] for r in ok], 95),
        "output_tokens_avg": (lambda v: sum(v) / len(v) if v else None)([r["output_tokens"] for r in ok if r["output_tokens"]]),
        "top_score_avg": (lambda v: sum(v) / len(v) if v else None)([r["top_score"] for r in ok if r["top_score"] is not None]),
    }


def _local_day(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone().date().isoformat()


@app.get("/api/overview")
def overview(days: int | None = 7):
    rows = load_traces(days)
    ok = [r for r in rows if not r["error"]]

    by_day = defaultdict(list)
    for r in rows:
        by_day[_local_day(r["created_at"])].append(r)
    daily = []
    for day in sorted(by_day):
        day_rows = by_day[day]
        s = summarize(day_rows)
        daily.append({"day": day, "questions": len(day_rows), "errors": s["errors"],
                      "latency_p50": s["latency_p50"], "latency_p95": s["latency_p95"],
                      "not_found": sum(1 for r in day_rows if r["not_found"]), "up": s["up"], "down": s["down"]})

    # Tempo médio por etapa, só nas perguntas que chegaram a gerar (não distorce com "não encontrei" sem LLM)
    generated = [r for r in ok if (r["t_generation"] or 0) > 0]
    basis = "generated" if generated else "all"
    generated = generated or ok
    stages = {s: (sum(r[f"t_{s}"] or 0 for r in generated) / len(generated) if generated else 0)
              for s in STAGES if s not in ("total", "ttft")}
    return {"days": days, "summary": summarize(rows), "daily": daily, "stages": stages, "stage_sample": len(generated),
            "stage_basis": basis}


def config_key(r: dict) -> tuple:
    return (r["llm_model"], r["embedding_model"], r["chunker"], bool(r["rerank"]), bool(r["hyde"]), r["multi_query"] or 0)


@app.get("/api/ranking")
def ranking(days: int | None = 30):
    groups = defaultdict(list)
    for r in load_traces(days):
        groups[config_key(r)].append(r)
    out = []
    for (model, emb, chunker, rerank, hyde, mq), rows in groups.items():
        out.append({
            "llm_model": model, "embedding_model": emb, "chunker": chunker,
            "rerank": rerank, "hyde": hyde, "multi_query": mq,
            **summarize(rows),
        })
    # Avaliação humana primeiro; sem avaliações, quem mais cita e menos falha
    out.sort(key=lambda g: (g["satisfaction"] if g["satisfaction"] is not None else -1,
                            g["citation_rate"] or 0, -(g["error_rate"] or 0), g["questions"]), reverse=True)
    return out


FILTERS = {
    "all": "",
    "down": "AND m.rating = -1",
    "up": "AND m.rating = 1",
    "not_found": "AND t.not_found = 1",
    "error": "AND t.error IS NOT NULL",
    "no_citation": "AND t.error IS NULL AND t.not_found = 0 AND t.has_citation = 0",
    "invalid_citation": "AND t.invalid_citations > 0",
    "slow": "",  # ordenado por latência no Python
}


@app.get("/api/traces")
def traces(days: int | None = 7, filter: str = "all", limit: int = Query(200, ge=1, le=1000)):
    if filter not in FILTERS:
        raise HTTPException(400, f"Filtro desconhecido: {filter}")
    where = FILTERS[filter]
    if "m.rating" in where:
        with closing(connect()) as db:
            if not _has_ratings(db):
                return []
    rows = load_traces(days, where, limit=None if filter == "slow" else limit)
    if filter == "slow":
        rows = sorted((r for r in rows if r["t_total"]), key=lambda r: r["t_total"], reverse=True)[:limit]
    keep = ("id", "created_at", "question", "search_query", "llm_model", "embedding_model", "chunker", "rerank",
            "hyde", "multi_query", "history_turns", "not_found", "has_citation", "invalid_citations", "error",
            "t_total", "t_ttft", "rating", "rating_comment", "num_docs", "top_score", "top_rerank", "cache_hit")
    return [{k: r[k] for k in keep} for r in rows]


@app.get("/api/traces/{trace_id}")
def trace(trace_id: int):
    rows = load_traces(None, "AND t.id = ?", (trace_id,))
    if not rows:
        raise HTTPException(404, "Pergunta não encontrada.")
    r = rows[0]
    r["sources"] = json.loads(r.pop("sources_json") or "[]")
    r["stages"] = {s: r.get(f"t_{s}") for s in STAGES}
    r["answer"] = r["answer_preview"]
    # A resposta inteira está na conversa (o trace guarda só o começo)
    if r["message_id"] and CONVERSATIONS_DB.exists():
        with closing(sqlite3.connect(f"file:{CONVERSATIONS_DB}?mode=ro", uri=True)) as db:
            msg = db.execute("SELECT content FROM messages WHERE id = ?", (r["message_id"],)).fetchone()
            if msg:
                r["answer"] = msg[0]
    return r


# ─────────────────────────────────────────────────────────────
# BENCHMARKS
# ─────────────────────────────────────────────────────────────

def _read_result(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("meta", {})
    summary = data.get("summary", {})
    cfg = data.get("config", {})
    retrieval = cfg.get("retrieval", {})
    return {
        "name": path.name,
        "label": meta.get("label") or "",
        # Execuções antigas (antes do monitor) não têm meta: a data vem do nome do arquivo
        "started_at": meta.get("started_at") or datetime.strptime(path.name[:15], "%Y%m%d-%H%M%S").isoformat(),
        "duration_s": meta.get("duration_s"),
        "questions": meta.get("questions") or len(data.get("rows", [])),
        "generate": meta.get("generate", any("answer" in r for r in data.get("rows", []))),
        "llm_model": meta.get("llm_model"),
        "judge_model": meta.get("judge_model"),
        "corpus": cfg.get("corpus", "base do chat"),
        "embedding": cfg.get("embedding"),
        "chunking": cfg.get("chunking"),
        "rerank": retrieval.get("use_reranker"),
        "hyde": retrieval.get("use_hyde"),
        "multi_query": retrieval.get("multi_query"),
        "summary": summary,
        "quality_score": summary.get("quality_score", quality_score(summary)),
    }


@app.get("/api/benchmarks")
def benchmarks():
    out = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            out.append(_read_result(path))
        except (OSError, ValueError, KeyError) as e:
            print(f"  ⚠️  Ignorando {path.name}: {e}")
    return out


@app.get("/api/benchmarks/result/{name}")
def benchmark(name: str):
    path = (RESULTS_DIR / name).resolve()
    if path.parent != RESULTS_DIR.resolve() or path.suffix != ".json" or not path.is_file():
        raise HTTPException(404, "Execução não encontrada.")
    try:
        return {**_read_result(path), "rows": json.loads(path.read_text(encoding="utf-8")).get("rows", [])}
    except (ValueError, KeyError) as e:
        raise HTTPException(422, f"Arquivo de resultado inválido: {e}")


class BenchmarkRun(BaseModel):
    label: str = Field("", max_length=60)
    embedding: str | None = None
    chunker: str | None = None
    model: str | None = None
    generate: bool = False
    rerank: bool = False
    hyde: bool = False
    multi_query: int = Field(0, ge=0, le=6)
    main_index: bool = False


_job: dict = {"running": False}
_job_lock = threading.Lock()


def _log(line: str) -> None:
    with _job_lock:
        _job["log"] = (_job.get("log", []) + [line])[-40:]


def _follow(proc: subprocess.Popen) -> None:
    """
    Lê a saída do benchmark: linhas @@PROGRESS atualizam o progresso, o resto vira log.
    Uma linha estranha nunca pode matar esta thread: se morresse, ninguém mais leria a
    saída (o processo travaria com o pipe cheio) e o job ficaria "rodando" para sempre.
    """
    code = None
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("@@PROGRESS "):
                try:
                    event = json.loads(line[len("@@PROGRESS "):])
                    with _job_lock:
                        if event["stage"] in ("question", "answered"):
                            _job.update(i=event["i"], total=event["total"],
                                        question=event.get("question", _job.get("question")),
                                        done_questions=event["i"] if event["stage"] == "answered" else event["i"] - 1)
                        elif event["stage"] == "start":
                            _job.update(total=event["total"])
                        elif event["stage"] == "done":
                            _job.update(result=event["result"])
                except (ValueError, KeyError, TypeError):
                    _log(f"(linha de progresso ilegível) {line}")
            elif line and "Loading weights" not in line and "unauthenticated requests" not in line:
                _log(line)
        code = proc.wait()
    except Exception as e:
        _log(f"(erro lendo o benchmark) {e}")
    finally:
        with _job_lock:
            _job.update(running=False, exit_code=code, finished_at=datetime.now().isoformat(timespec="seconds"))
            if code != 0 and not _job.get("cancelled"):
                _job["error"] = next((l for l in reversed(_job.get("log", [])) if l.strip()), f"saiu com código {code}")


@app.post("/api/benchmarks/run")
def run_benchmark(run: BenchmarkRun):
    if run.chunker and run.chunker not in config.CHUNKER_CHOICES:
        raise HTTPException(400, f"Chunker desconhecido: {run.chunker}")
    if run.embedding and run.embedding not in {*config.EMBEDDING_CHOICES, config.embedding_config.model_name}:
        raise HTTPException(400, f"Modelo de embedding desconhecido: {run.embedding}")
    with _job_lock:
        if _job.get("running"):
            raise HTTPException(409, "Já existe um benchmark rodando.")
        cmd = [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--progress"]
        # "--flag=valor": um nome começando com "-" não vira outra opção
        for flag, value in (("--label", run.label), ("--embedding", run.embedding), ("--chunker", run.chunker),
                            ("--model", run.model)):
            if value:
                cmd.append(f"{flag}={value}")
        if run.generate:
            cmd.append("--generate")
        # Sempre explícito: desmarcado significa desligado, não "o que estiver no .env"
        cmd.append("--rerank" if run.rerank else "--no-rerank")
        cmd.append("--hyde" if run.hyde else "--no-hyde")
        cmd.append(f"--multi-query={run.multi_query}")
        if run.main_index:
            cmd.append("--main-index")
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        _job.clear()
        _job.update(running=True, started_at=datetime.now().isoformat(timespec="seconds"), request=run.model_dump(),
                    i=0, total=None, done_questions=0, question=None, log=[], pid=proc.pid)
        _job["_proc"] = proc
    threading.Thread(target=_follow, args=(proc,), daemon=True).start()
    return {"ok": True}


@app.get("/api/benchmarks/job")
def job_status():
    with _job_lock:
        return {k: v for k, v in _job.items() if not k.startswith("_")}


@app.post("/api/benchmarks/job/cancel")
def cancel_job():
    with _job_lock:
        proc = _job.get("_proc")
        if not _job.get("running") or not proc:
            raise HTTPException(409, "Nenhum benchmark rodando.")
        _job["cancelled"] = True
        proc.terminate()
    return {"ok": True}


@app.get("/api/options")
def options():
    models, ollama_error = [], None
    if config.llm_config.backend == "ollama":
        try:
            with urllib.request.urlopen(f"{config.llm_config.ollama_host.rstrip('/')}/api/tags", timeout=3) as r:
                models = sorted(m["name"] for m in json.load(r)["models"] if "embed" not in m["name"])
        except Exception as e:
            ollama_error = str(e)
    try:
        golden_n = len(json.loads(GOLDEN.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        golden_n = 0
    lc = config.llm_config
    return {
        "embeddings": list(dict.fromkeys([config.embedding_config.model_name, *config.EMBEDDING_CHOICES])),
        "chunkers": list(config.CHUNKER_CHOICES),
        "chunker_descriptions": config.CHUNKER_CHOICES,
        "models": models,
        "default_embedding": config.embedding_config.model_name,
        "default_chunker": config.chunking_config.strategy,
        "default_model": lc.ollama_model if lc.backend == "ollama" else lc.model,
        "judge_model": lc.ollama_judge_model if lc.backend == "ollama" else lc.judge_model,
        "llm_backend": lc.backend,
        "golden_questions": golden_n,
        "ollama_error": ollama_error,
    }


# ─────────────────────────────────────────────────────────────
# SAÚDE DO SISTEMA
# ─────────────────────────────────────────────────────────────

def _get_json(url: str, timeout: float = 3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


@app.get("/api/health")
def health():
    out: dict = {"chat_url": CHAT_URL, "checked_at": datetime.now().isoformat(timespec="seconds")}
    try:
        out["chat"] = {"ok": True, **_get_json(f"{CHAT_URL}/api/status")}
    except Exception as e:
        out["chat"] = {"ok": False, "error": str(e)}

    if config.llm_config.backend == "ollama":
        host = config.llm_config.ollama_host.rstrip("/")
        try:
            loaded = _get_json(f"{host}/api/ps").get("models", [])
            installed = _get_json(f"{host}/api/tags").get("models", [])
            out["ollama"] = {"ok": True, "host": host, "installed": [m["name"] for m in installed],
                             "loaded": [{"name": m["name"], "vram_gb": round(m.get("size_vram", 0) / 1e9, 1),
                                         "expires_at": m.get("expires_at")} for m in loaded]}
        except Exception as e:
            out["ollama"] = {"ok": False, "host": host, "error": str(e)}

    files = {"telemetry.db": TELEMETRY_DB, "conversations.db": CONVERSATIONS_DB,
             "chroma_db": Path(config.vector_store_config.chroma_path)}
    sizes = {}
    for name, path in files.items():
        if path.is_dir():
            sizes[name] = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        elif path.exists():
            sizes[name] = path.stat().st_size
    out["storage"] = sizes

    with closing(connect()) as db:
        row = db.execute("SELECT COUNT(*), MIN(created_at), MAX(created_at) FROM traces").fetchone()
        out["traces"] = {"count": row[0], "first": row[1], "last": row[2]}
        if CONVERSATIONS_DB.exists():
            out["conversations"] = db.execute("SELECT COUNT(*) FROM conv.conversations").fetchone()[0]

    if config.vector_store_config.backend == "chroma":
        try:
            import chromadb
            client = chromadb.PersistentClient(path=config.vector_store_config.chroma_path)
            indexes = []
            for c in client.list_collections():
                col = client.get_collection(getattr(c, "name", c))
                metas = col.get(include=["metadatas"])["metadatas"]
                indexes.append({"name": col.name, "chunks": len(metas),
                                "documents": len({m.get("source") for m in metas}),
                                "embedding": next((m.get("embedding_model") for m in metas), None)})
            out["indexes"] = sorted(indexes, key=lambda i: i["name"])
        except Exception as e:
            out["indexes_error"] = str(e)
    return out


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Painel de observabilidade do RAG")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    print(f"\n📈 RAG Monitor em http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port)
