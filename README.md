## Architecture

```mermaid
flowchart LR
  Q[Question] --> D[Dense search<br/>bge-small + Qdrant]
  Q --> B[BM25 keyword search]
  D --> F[Reciprocal Rank Fusion<br/>top 30]
  B --> F
  F --> R[Cross-encoder reranker<br/>top 3]
  R --> P[Grounded prompt]
  P --> L[LLM via Ollama]
  L --> A[Answer with citations<br/>or a clean refusal]
```

## Run the app

```
python -m uvicorn src.api.main:app --port 8000      # API (docs at /docs)
python -m streamlit run app/streamlit_app.py        # UI at localhost:8501
```

Or with Docker: `docker compose up` (Ollama runs on the host).

## End-to-end evaluation

N answerable questions (graded by hand) and N unanswerable questions (checked automatically). Fill in from `eval/e2e_results.csv`:

| Setup | Answered | Correct | Right paper in sources | Correct refusals | Median latency |
|---|---|---|---|---|---|
| llama3.2:3b, 3 chunks x 1000 chars | | | | | |

## Limitations

- The language model is a 3B model on CPU, so answers take 15-30 s and can still contain mistakes. Always check the cited sources.
- Retrieval struggles when a title-and-abstract chunk outranks the passage with the detailed answer.
- The evaluation sets are small (differences under about 3 questions are noise), and graded by one person.
- No file upload, conversation memory, tracing or hosted deployment yet.