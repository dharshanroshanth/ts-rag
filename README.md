# ts-rag

Minimal, fast **offline Local RAG** (Notes & Code Search Assistant) built with **TypeScript**, **Node 24 native `node:sqlite` + `node:http`**, and **Ollama** (`nomic-embed-text` + `qwen2.5-coder:3b`) — **zero runtime dependencies**.

## Prerequisites
- **Node.js 24+** (`node:sqlite` built in) and **pnpm**
- **Ollama** running locally (`http://127.0.0.1:11434`) with:
  ```powershell
  ollama pull nomic-embed-text
  ollama pull qwen2.5-coder:3b
  ```

## Quick Start

```powershell
pnpm install
pnpm build

# 1. Index a folder of notes/code
node dist/cli.js index ./sample-docs

# 2. Ask questions with exact [file:start-end] citations
node dist/cli.js ask "What is the PostgreSQL statement timeout and retry policy?"

# 3. Or launch the local Web UI (http://127.0.0.1:8001)
node dist/cli.js serve --port 8001

# 4. Run the 20-case Retrieval & Grounding AI Eval suite
pnpm run eval              # Offline benchmark comparing Dense baseline vs Hybrid + Refusal Gate
node dist/cli.js eval --ollama  # Optional: evaluate against live local Ollama models
```

## Verification & Tests

```powershell
pnpm build         # TypeScript strict compile (tsc)
pnpm test          # Unit, failure-mode, HTTP API & AI Eval quality gate tests (vitest)
pnpm run eval      # Prints A/B retrieval/refusal metrics across 20 ground-truth cases
pnpm run test:e2e  # Headless Chromium Web UI E2E test (Playwright)
```

## Retrieval & Eval Benchmarks (20 Ground-Truth Cases)
- **Hybrid Scoring (`src/store.ts`):** Combines cosine similarity (`0.55`) with identifier-aware Okapi BM25 (`0.45`) and a bounded minimum score refusal gate (`src/engine.ts`) so exact symbols (`pg_advisory_xact_lock`, `STATEMENT_TIMEOUT_MS`) rank #1 and unanswerable queries refuse cleanly.
- **Measured Offline Benchmark (`node dist/cli.js eval`):**
  - `dense` baseline (`minScore: 0`): `Recall@1 = 0.875`, `MRR = 0.9375`, `Refusal Accuracy = 0.0`
  - `hybrid` + refusal gate (`minScore: 0.35`): `Recall@1 = 1.0`, `MRR = 1.0`, `Citation Accuracy = 1.0`, `Refusal Accuracy = 1.0`, `p95 = 0.374ms`

## Reliability & Failure-Mode Guarantees
- **Incremental SHA-256 indexing:** Unchanged files are skipped (`0` extra embeddings); deleted files are pruned via SQLite foreign-key cascade.
- **Safe file handling:** Skips ignored folders (`.git`, `node_modules`, `dist`, `.venv`), binary/non-UTF-8 files, and files > 1 MiB.
- **Bounded Ollama calls:** `60s` abort timeout and clear `OllamaUnavailableError` (`503` in HTTP API, non-zero exit in CLI) when Ollama is stopped.
- **Numeric guards:** Cosine similarity safely returns `0` on zero-norm or mismatched vectors instead of `NaN`.
