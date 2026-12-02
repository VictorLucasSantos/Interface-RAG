# Interface-RAG — chat do RAG

Interface web para **alimentar a base** (enviar arquivos, colar texto, remover
documentos) e **perguntar** aos seus documentos, com respostas em streaming e
citações. Guarda as conversas, usa o histórico como contexto e recebe 👍/👎.

O algoritmo vem do **[RAG-Core](https://github.com/VictorLucasSantos/RAG-Core)**
(pacote `rag_core`). O painel de qualidade e desempenho é o
**[RAG-Monitor](https://github.com/VictorLucasSantos/RAG-Monitor)**.

## 🚀 Como usar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt       # instala o rag-core do GitHub
# Desenvolvendo o núcleo junto? Clone o RAG-Core ao lado e: pip install -e ../RAG-Core

# Copie .env.example para .env (modelos do Ollama ou Claude, embedding, chunker...)
python app/server.py                  # http://127.0.0.1:8765
python app/server.py --host 0.0.0.0   # acessível por outras máquinas da rede

pytest
```

## Dados

Por padrão os dados ficam **nesta pasta** (é o `RAG_HOME`): `docs/` (seus
documentos), `data/` (índices, conversas, telemetria) e `eval/results/` (benchmarks).
Para usar outra pasta, defina `RAG_HOME` no `.env`. O monitor precisa apontar para a
mesma pasta.

## Estrutura

```
app/server.py           # FastAPI: base, seletores de índice/modelo, chat com SSE, avaliações
app/conversations.py    # conversas e avaliações (SQLite em RAG_HOME/data/conversations.db)
app/static/index.html   # página única, sem build
tests/                  # testes das conversas e avaliações
```

Endpoints e detalhes no topo de `app/server.py`. Como o RAG funciona e como ler as
métricas: [EXPLICACAO.md no RAG-Core](https://github.com/VictorLucasSantos/RAG-Core/blob/main/EXPLICACAO.md).
