"""
src/evaluation/metrics.py — Avaliação do sistema RAG.

"Funciona na minha pergunta de teste" não é avaliação. Precisamos de um
golden set (perguntas + fontes esperadas + resposta de referência) e métricas
separadas para as duas metades do sistema:

RETRIEVAL (barato, determinístico — rode a cada mudança de chunking/embedding):
  - Hit rate@k : % de perguntas em que alguma fonte esperada aparece no top-k
  - MRR        : média de 1/posição da primeira fonte correta (premia vir no topo)
  - Recall@k   : % das fontes esperadas que apareceram no top-k

GERAÇÃO (LLM-as-judge, custa chamadas de API — inspirado no RAGAS):
  - Faithfulness     : fração das afirmações da resposta suportadas pelo contexto
  - Answer relevancy : a resposta responde à pergunta? (1-5)
  - Correctness      : concorda com a resposta de referência? (1-5)

SINAIS DE PRODUÇÃO (grátis, calculados em toda resposta — ver answer_signals):
  - não encontrei, citou ou não, citações inválidas, cobertura de citação, truncada
"""

import json
import re

from src.generation.generator import NOT_FOUND
from src.llm import parse_json


def _matches_source(doc: dict, expected: str) -> bool:
    meta = doc.get("metadata", {})
    return expected in {meta.get("file_name"), meta.get("source")}


def retrieval_metrics(docs: list[dict], expected_sources: list[str]) -> dict:
    """Métricas de uma pergunta. `docs` em ordem de ranking."""
    if not expected_sources:
        return {}
    first_hit = next(
        (rank for rank, d in enumerate(docs, 1) if any(_matches_source(d, e) for e in expected_sources)),
        None,
    )
    found = {e for e in expected_sources if any(_matches_source(d, e) for d in docs)}
    return {
        "hit": first_hit is not None,
        "reciprocal_rank": 1 / first_hit if first_hit else 0.0,
        "recall": len(found) / len(expected_sources),
    }


def answer_signals(answer: str, sources: list[dict]) -> dict:
    """
    Sinais de qualidade baratos de UMA resposta, sem chamar LLM — servem para
    monitorar produção, onde não há resposta de referência.

      not_found          : respondeu "não encontrei" (abstenção)
      has_citation       : citou ao menos um documento válido
      invalid_citations  : números [n] que não existem no prompt (citação inventada)
      cited_count        : quantos documentos diferentes foram citados
      citation_coverage  : citados / documentos entregues ao modelo
      truncated, refused : estourou max_tokens / o modelo recusou
    """
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    valid = {s["n"] for s in sources}
    text = answer.strip()
    # O modelo às vezes copia as aspas do prompt, põe em negrito ou abre com "Desculpe, ..."
    opening = re.sub(r"[\"“”*_>`]", "", text[:160]).lower()
    return {
        "not_found": "não encontrei essa informação" in opening or opening.lstrip().startswith("não encontrei"),
        "has_citation": bool(cited & valid),
        "invalid_citations": len(cited - valid),
        "cited_count": len(cited & valid),
        "sources_count": len(sources),
        "citation_coverage": len(cited & valid) / len(sources) if sources else 0.0,
        "truncated": "[resposta truncada" in answer,
        "refused": text.startswith("O modelo recusou"),
    }


def percentile(values: list[float], p: float) -> float | None:
    """Percentil com interpolação linear (p em 0-100). None se não houver valores."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    pos = (len(values) - 1) * p / 100
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


# Peso de cada métrica na nota de qualidade. Fidelidade e correção pesam o dobro:
# uma resposta inventada ou errada é pior do que um documento achado na posição 2.
QUALITY_WEIGHTS = {
    "hit": 1.0,
    "reciprocal_rank": 1.0,
    "recall": 1.0,
    "faithfulness": 2.0,
    "answer_relevancy": 1.0,   # 1-5 → 0-1
    "correctness": 2.0,        # 1-5 → 0-1
    "abstention": 1.0,         # disse "não encontrei" quando devia
    "false_abstention": 1.0,   # disse "não encontrei" quando a resposta existia (invertida)
}


def quality_score(summary: dict) -> float:
    """
    Nota de 0 a 100 de uma execução do benchmark: média ponderada (QUALITY_WEIGHTS)
    das métricas presentes, todas levadas para 0-1 com "maior é melhor".
    Só retrieval → considera hit/MRR/recall; com --generate entra a geração.
    """
    total = weight = 0.0
    for key, w in QUALITY_WEIGHTS.items():
        if key not in summary:
            continue
        value = summary[key]
        if key in ("answer_relevancy", "correctness"):
            value = (value - 1) / 4 if value >= 1 else 0.0
        elif key == "false_abstention":
            value = 1 - value
        total += w * max(0.0, min(1.0, value))
        weight += w
    return round(100 * total / weight, 1) if weight else 0.0


def aggregate(rows: list[dict]) -> dict:
    """Média de cada métrica numérica/booleana sobre todas as perguntas."""
    keys = {k for r in rows for k, v in r.items() if isinstance(v, (int, float, bool))}
    summary = {}
    for k in sorted(keys):
        values = [float(r[k]) for r in rows if k in r]
        summary[k] = sum(values) / len(values) if values else 0.0
    return summary


JUDGE_PROMPT = """Avalie a resposta de um sistema RAG.

<contexto>
{context}
</contexto>

<pergunta>
{question}
</pergunta>

<resposta>
{answer}
</resposta>

<resposta_de_referencia>
{reference}
</resposta_de_referencia>

Critérios:
- claims_total: quantas afirmações factuais distintas a resposta faz (dizer "não encontrei" conta 0).
- claims_supported: quantas dessas afirmações são sustentadas pelo CONTEXTO (não pelo seu conhecimento).
- unsupported_claims: liste as afirmações não sustentadas pelo contexto.
- answer_relevancy: 1-5, o quanto a resposta atende à pergunta.
- correctness: 1-5, o quanto concorda com a resposta de referência (use 0 se não houver referência).

Responda em JSON com os campos claims_total, claims_supported, unsupported_claims, answer_relevancy e correctness."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims_total": {"type": "integer"},
        "claims_supported": {"type": "integer"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "answer_relevancy": {"type": "integer"},
        "correctness": {"type": "integer"},
    },
    "required": ["claims_total", "claims_supported", "unsupported_claims", "answer_relevancy", "correctness"],
    "additionalProperties": False,
}


class LLMJudge:
    def __init__(self, llm):
        self.llm = llm

    def judge(self, question: str, answer: str, docs: list[dict], reference: str = "") -> dict:
        context = "\n\n---\n\n".join(d["text"] for d in docs) or "(nenhum documento recuperado)"
        response = self.llm.complete(
            JUDGE_PROMPT.format(
                context=context, question=question, answer=answer, reference=reference or "(sem referência)",
            ),
            max_tokens=4000,
            schema=JUDGE_SCHEMA,
        )
        if response.refused:
            return {"judge_error": "refusal"}
        try:
            verdict = parse_json(response)
        except json.JSONDecodeError:
            return {"judge_error": "resposta fora do formato JSON"}

        total = verdict["claims_total"]
        result = {
            # Sem afirmações (ex.: "não encontrei") não há o que alucinar
            "faithfulness": min(verdict["claims_supported"] / total, 1.0) if total else 1.0,
            "answer_relevancy": verdict["answer_relevancy"],
            "unsupported_claims": verdict["unsupported_claims"],
        }
        if reference:
            result["correctness"] = verdict["correctness"]
        return result
