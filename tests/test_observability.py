from app.conversations import ConversationStore
from src.evaluation.metrics import answer_signals, percentile, quality_score
from src.generation.generator import NOT_FOUND
from src.observability.telemetry import TelemetryStore, trace_from_result

SOURCES = [{"n": 1, "label": "a.md", "id": "a"}, {"n": 2, "label": "b.md", "id": "b"}]


def test_answer_signals_citations():
    s = answer_signals("São 30 dias [1] e o formulário é o FER-07 [1][7].", SOURCES)
    assert s["has_citation"] and s["cited_count"] == 1
    assert s["invalid_citations"] == 1            # [7] não existe no prompt
    assert s["citation_coverage"] == 0.5
    assert not s["not_found"] and not s["truncated"]


def test_answer_signals_not_found_and_truncated():
    assert answer_signals(NOT_FOUND, [])["not_found"]
    assert answer_signals("Texto [1]\n\n[resposta truncada: limite de tokens atingido]", SOURCES)["truncated"]
    assert not answer_signals("Sem citar nada.", SOURCES)["has_citation"]


def test_percentile_interpolates_and_ignores_none():
    assert percentile([1, 2, 3, 4, None], 50) == 2.5
    assert percentile([10], 95) == 10
    assert percentile([], 50) is None


def test_quality_score_normalizes_scales():
    assert quality_score({"hit": 1.0, "reciprocal_rank": 1.0, "recall": 1.0}) == 100.0
    # Relevância/correção 1-5 viram 0-1; false_abstention é invertida
    assert quality_score({"answer_relevancy": 3.0, "false_abstention": 0.0}) == 75.0
    assert quality_score({"faithfulness": 0.5, "hit": 1.0}) == round(100 * (2 * 0.5 + 1) / 3, 1)
    assert quality_score({}) == 0.0


def test_telemetry_record_and_trace_fields(tmp_path):
    store = TelemetryStore(tmp_path / "t.db")
    result = {
        "answer": "30 dias [1].", "model": "m", "search_query": "q", "usage": {"input_tokens": 10, "output_tokens": 3},
        "sources": SOURCES, "cited": [SOURCES[0]],
        "retrieval": {"candidates": 7, "docs": [{"id": "a", "score": 0.8, "rrf_score": 0.02}, {"id": "b", "score": 0.5}]},
        "timings": {"dense": 0.1, "generation": 2.0, "ttft": 0.4, "total": 2.2},
    }
    fields = trace_from_result(result, answer_signals(result["answer"], SOURCES))
    assert fields["top_score"] == 0.8 and fields["t_ttft"] == 0.4 and fields["input_tokens"] == 10
    assert fields["sources_json"][0]["cited"] and not fields["sources_json"][1]["cited"]

    trace_id = store.record(question="Quantos dias?", **fields, not_a_column="ignorado")
    row = dict(store.connect().execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone())
    assert row["has_citation"] == 1 and row["t_total"] == 2.2 and row["question"] == "Quantos dias?"


def test_rating_only_on_assistant_messages(tmp_path):
    store = ConversationStore(tmp_path / "c.db")
    conv = store.create("p")
    user_id = store.add_message(conv["id"], "user", "p")
    bot_id = store.add_message(conv["id"], "assistant", "r")
    assert not store.rate(user_id, 1)
    assert store.rate(bot_id, -1, "  faltou o prazo  ")
    msg = store.get(conv["id"])["messages"][1]
    assert (msg["id"], msg["rating"], msg["rating_comment"]) == (bot_id, -1, "faltou o prazo")
    assert store.rate(bot_id, None, "ignorado")      # remover a avaliação também limpa o comentário
    msg = store.get(conv["id"])["messages"][1]
    assert msg["rating"] is None and msg["rating_comment"] is None


# ── Correções da revisão e melhorias de desempenho ──

from src.generation.prompt_builder import fit_to_budget
from src.retrieval.hybrid_search import BM25Retriever, reciprocal_rank_fusion


def test_rrf_keeps_dense_and_bm25_scores_apart():
    dense = [{"id": "x", "text": "x", "score": 0.81}]
    bm25 = [{"id": "x", "text": "x", "bm25_score": 7.3}, {"id": "y", "text": "y", "bm25_score": 2.0}]
    fused = {d["id"]: d for d in reciprocal_rank_fusion([dense, bm25])}
    assert fused["x"]["score"] == 0.81 and fused["x"]["bm25_score"] == 7.3
    assert "score" not in fused["y"]          # só o BM25 achou: não tem similaridade vetorial


def test_bm25_does_not_fill_the_vector_score_field():
    bm = BM25Retriever()
    # Com um documento só o IDF do BM25 fica negativo: o corpus precisa de mais de um
    bm.index([{"id": "a", "text": "chamado TI-1180 bloqueia acesso", "metadata": {}},
              {"id": "b", "text": "férias de trinta dias", "metadata": {}},
              {"id": "c", "text": "licença de vinte dias", "metadata": {}}])
    hit = bm.search("TI-1180")[0]
    assert "bm25_score" in hit and "score" not in hit


def test_not_found_detected_with_quotes_bold_or_lead_in():
    for answer in ['"Não encontrei essa informação nos documentos disponíveis."',
                   "**Não encontrei essa informação nos documentos disponíveis.**",
                   "Desculpe, mas não encontrei essa informação nos documentos disponíveis."]:
        assert answer_signals(answer, [])["not_found"], answer
    assert not answer_signals("Encontrei: são 30 dias [1].", SOURCES)["not_found"]


def test_fit_to_budget_truncates_last_doc_when_room_is_useful():
    docs = [{"id": "1", "text": "a" * 1000}, {"id": "2", "text": "b" * 3000}]
    kept = fit_to_budget(docs, 2000)
    assert [d["id"] for d in kept] == ["1", "2"] and kept[1]["truncated"]
    assert len(kept[1]["text"]) < 1100
    assert [d["id"] for d in fit_to_budget(docs, 1200)] == ["1"]   # sobrariam 200: não vale a pena


class _Embedder:
    model_name = "fake-embed"
    def embed_texts(self, texts, is_query=False): return [[1.0, 0.0] for _ in texts]
    def embed_query(self, q): return [1.0, 0.0]


class _Store:
    collection_name = "fake"
    DOCS = [{"id": "c1", "text": "Férias: 30 dias corridos.", "metadata": {"file_name": "rh.md"}}]
    def search(self, vector, k=5, filters=None): return [{**d, "score": 0.9} for d in self.DOCS]
    def get_all(self): return list(self.DOCS)


class _LLM:
    model = "fake-llm"
    def __init__(self): self.calls = 0
    def complete(self, prompt, on_text=None, **kw):
        from src.llm import LLMResponse
        self.calls += 1
        if on_text:
            on_text("São 30 dias [1].")
        return LLMResponse(text="São 30 dias [1].", model=self.model)


def test_pipeline_caches_answers_and_measures_end_to_end_ttft(tmp_path):
    from src.generation.generator import RAGGenerator
    from src.pipeline import RAGPipeline
    pipe = RAGPipeline(use_reranker=False, multi_query=0, use_hyde=False, embedder=_Embedder(), vector_store=_Store(),
                       parent_store_path=str(tmp_path / "p.json"))
    llm = _LLM()
    pipe._generator = RAGGenerator(llm)
    streamed = []
    first = pipe.ask("Quantos dias de férias?", stream=streamed.append)
    assert not first["cache_hit"] and first["timings"]["ttft"] is not None
    assert first["timings"]["ttft"] >= first["timings"]["llm_ttft"]      # de ponta a ponta inclui a busca
    again = pipe.ask("  quantos dias de FÉRIAS  ", stream=streamed.append)   # normalizada: mesma chave
    assert again["cache_hit"] and again["answer"] == first["answer"] and llm.calls == 1
    assert streamed[-1] == first["answer"]
    pipe.refresh()                                                          # reindexou: cache limpo
    assert not pipe.ask("Quantos dias de férias?")["cache_hit"] and llm.calls == 2
