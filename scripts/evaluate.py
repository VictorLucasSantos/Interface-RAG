"""
scripts/evaluate.py — Benchmark do RAG contra um golden set.

Formato do golden set (JSON):
  [
    {
      "question": "Quantos dias de férias...?",
      "expected_sources": ["politica_ferias.md"],      # file_name ou source; [] = deve dizer "não encontrei"
      "reference_answer": "30 dias corridos..."          # opcional
    }
  ]

ÍNDICE ISOLADO (padrão): os documentos de --corpus (examples/) são indexados numa
coleção própria ("bench__…"), separada da base do chat. Assim o benchmark é
reprodutível, não depende do que está em docs/ e nunca mexe nela. Use
--main-index para medir a base do chat (com um golden set sobre os seus documentos).

Uso:
  python scripts/evaluate.py                                  # só retrieval (rápido, sem LLM)
  python scripts/evaluate.py --rerank --chunker parent_child  # compara configurações
  python scripts/evaluate.py --generate                       # + geração e LLM-as-judge
  python scripts/evaluate.py --generate --model qwen3.5:9b    # outro modelo do Ollama
  python scripts/evaluate.py --main-index --golden meu_golden.json

Os resultados ficam em eval/results/*.json — o monitor (monitor/server.py) lê de lá.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # emojis no Windows; progresso em tempo real
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # source_id() é relativo ao diretório atual

import config
from src.evaluation.metrics import LLMJudge, aggregate, answer_signals, percentile, quality_score, retrieval_metrics
from src.llm import get_llm
from src.pipeline import Indexer, RAGPipeline, build_embedder, build_vector_store

RESULTS_DIR = ROOT / "eval" / "results"
BENCH_PARENTS = config.DATA_DIR / "bench_parents.json"


def progress(enabled: bool, **data) -> None:
    """Linha de progresso legível por máquina (o monitor acompanha o benchmark por ela)."""
    if enabled:
        print("@@PROGRESS " + json.dumps(data, ensure_ascii=False))


def build_pipeline(args) -> tuple[RAGPipeline, dict]:
    embedding = args.embedding or config.embedding_config.model_name
    chunker = args.chunker or config.chunking_config.strategy
    embedder = build_embedder(embedding)
    if args.main_index:
        store = build_vector_store(embedder, chunker)
        parents = config.vector_store_config.parent_store_path
        corpus = "base do chat (docs/)"
    else:
        # Índice isolado do benchmark: coleção e parents próprios, sincronizados com o corpus
        store = build_vector_store(embedder, chunker, base="bench")
        parents = str(BENCH_PARENTS)
        corpus = Path(args.corpus).resolve().relative_to(ROOT).as_posix() if Path(args.corpus).resolve().is_relative_to(ROOT) else args.corpus
        print(f"📚 Preparando índice do benchmark ({corpus}, {embedding.split('/')[-1]} + {chunker})...")
        stats = Indexer(strategy=chunker, embedder=embedder, vector_store=store, parent_store_path=parents).index(args.corpus)
        print(f"   novos {stats['new']} · atualizados {stats['updated']} · inalterados {stats['unchanged']}")
    pipeline = RAGPipeline(
        use_reranker=args.rerank, multi_query=args.multi_query, use_hyde=args.hyde,
        embedder=embedder, vector_store=store, parent_store_path=parents,
    )
    if args.model and config.llm_config.backend == "ollama":
        pipeline.generator.llm.model = args.model
        pipeline.query_transformer.llm.model = args.model
    if not store.indexed_documents():
        raise SystemExit("❌ O índice avaliado está vazio — nada para buscar.")
    return pipeline, {"embedding": embedding, "chunking": chunker, "corpus": corpus}


def main():
    parser = argparse.ArgumentParser(description="Benchmark do sistema RAG")
    parser.add_argument("--golden", default=str(ROOT / "eval" / "golden_set.json"))
    parser.add_argument("--corpus", default=str(ROOT / "examples"), help="Documentos do índice isolado do benchmark")
    parser.add_argument("--main-index", action="store_true", help="Avalia a base do chat em vez do índice isolado")
    parser.add_argument("--embedding", default=None, help="Modelo de embedding (padrão: o do .env)")
    parser.add_argument("--chunker", default=None, help="auto | recursive | markdown | parent_child")
    parser.add_argument("--model", default=None, help="Modelo do Ollama para gerar (e para multi-query/HyDE)")
    parser.add_argument("--generate", action="store_true", help="Também gera respostas e avalia com LLM-as-judge")
    # --rerank / --no-rerank (sem nenhum dos dois = valor do .env)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--multi-query", type=int, default=None, metavar="N")
    parser.add_argument("--hyde", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--label", default="", help="Nome curto da execução (aparece no monitor)")
    parser.add_argument("--progress", action="store_true", help="Emite linhas @@PROGRESS em JSON")
    args = parser.parse_args()

    started = time.time()
    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    pipeline, index_info = build_pipeline(args)
    judge_llm = get_llm("judge") if args.generate else None
    judge = LLMJudge(judge_llm) if judge_llm else None
    # Aquece tudo que é carregado sob demanda (embedding, BM25, reranker): senão a 1ª
    # pergunta mede o carregamento (~10 s ou mais), não a busca
    pipeline.embedder.embed_query("aquecimento")
    pipeline.retriever.bm25
    if pipeline.retriever.reranker:
        pipeline.retriever.reranker.model
    progress(args.progress, stage="start", total=len(golden))

    rows = []
    for i, item in enumerate(golden, 1):
        question, expected = item["question"], item.get("expected_sources", [])
        progress(args.progress, stage="question", i=i, total=len(golden), question=question)
        retrieval = pipeline.retrieve(question)
        row = {
            "question": question,
            "expected_sources": expected,
            "retrieved": [d.get("metadata", {}).get("file_name") for d in retrieval["docs"]],
            "retrieval_latency_s": sum(retrieval["timings"].values()),
            **retrieval_metrics(retrieval["docs"], expected),
        }

        if judge:
            # on_text vazio: só para medir quanto o LLM demora até o 1º token
            result = pipeline.generator.generate(question, retrieval["docs"], on_text=lambda _: None)
            signals = answer_signals(result["answer"], result["sources"])
            row.update(
                answer=result["answer"],
                generation_latency_s=result["timings"]["generation"],
                llm_ttft_s=result["timings"]["llm_ttft"],
                # Tokens: a latência varia muito com o tamanho da resposta; tokens/s não
                output_tokens=(result.get("usage") or {}).get("output_tokens"),
                input_tokens=(result.get("usage") or {}).get("input_tokens"),
                has_citation=signals["has_citation"],
                invalid_citations=signals["invalid_citations"],
            )
            # Pergunta sem fonte esperada: o certo é dizer "não encontrei" (abstenção)
            if expected:
                row["false_abstention"] = signals["not_found"]
            else:
                row["abstention"] = signals["not_found"]
            row.update(judge.judge(question, result["answer"], retrieval["docs"], item.get("reference_answer", "")))

        # Perguntas sem fonte esperada testam o "não encontrei" — não entram no hit rate
        status = "➖" if "hit" not in row else ("✅" if row["hit"] else "❌")
        print(f"{status} [{i}/{len(golden)}] {question[:70]}")
        if judge and row.get("unsupported_claims"):
            print(f"     ⚠️  não suportado: {row['unsupported_claims']}")
        progress(args.progress, stage="answered", i=i, total=len(golden), ok=row.get("hit"))
        rows.append(row)

    summary = aggregate(rows)
    for key in ("retrieval_latency_s", "generation_latency_s", "llm_ttft_s"):
        values = [r[key] for r in rows if key in r]
        if values:
            summary[key.replace("_s", "_p50_s")] = percentile(values, 50)
            summary[key.replace("_s", "_p95_s")] = percentile(values, 95)
    gen = [r for r in rows if r.get("output_tokens") and r.get("generation_latency_s")]
    if gen:
        summary["generation_tokens_per_s"] = sum(r["output_tokens"] for r in gen) / sum(r["generation_latency_s"] for r in gen)
    summary["quality_score"] = quality_score(summary)

    print("\n" + "=" * 60)
    print(f"📊 Resumo ({len(rows)} perguntas, k={config.retrieval_config.k_final})")
    for key, value in summary.items():
        print(f"   {key:26s} {value:.3f}")
    print("=" * 60)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", args.label.lower()).strip("-")
    out = RESULTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}{'-' + slug if slug else ''}.json"
    out.write_text(json.dumps({
        "meta": {
            "label": args.label,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
            "duration_s": time.time() - started,
            "golden": Path(args.golden).name,
            "questions": len(rows),
            "generate": args.generate,
            "llm_model": pipeline.generator.llm.model if args.generate else None,
            "judge_model": getattr(judge_llm, "model", None),
        },
        "config": {**index_info, "retrieval": vars(pipeline.retriever.config)},
        "summary": summary,
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 Detalhes em {out.relative_to(ROOT)}")
    progress(args.progress, stage="done", result=out.name, summary=summary)


if __name__ == "__main__":
    main()
