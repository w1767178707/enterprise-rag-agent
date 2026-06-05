# RAG Evaluation

The project includes a lightweight RAG evaluation endpoint for comparing retrieval configurations.

## Metrics

- Recall@k measures whether expected documents are retrieved.
- Precision@k measures how much of the returned set is expected.
- MRR measures how early the first relevant document appears.
- nDCG@k measures ranking quality.
- Answer Keyword Hit measures whether generated answers contain expected concepts.

## Evaluation Workflow

1. Build a small golden set of questions.
2. Provide expected document IDs or expected keywords.
3. Run `/eval/run`.
4. Compare different `top_k`, chunk size, overlap, query planning and rerank settings.

## Recommended Experiments

- Hybrid search versus vector-only search.
- Rerank enabled versus disabled.
- Agentic query planning versus single-query retrieval.
- Chunk size 600, 900 and 1200.
- Different Embedding dimensions.

## Production Extensions

- Faithfulness evaluation.
- Citation coverage evaluation.
- Context precision and context recall.
- Cost and latency tracing.
- Human-labeled golden datasets.
