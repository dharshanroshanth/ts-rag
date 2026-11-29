# RFC-001: Minimal Offline Local RAG (`py-rag` vs `ts-rag`)

## Goal
Build two minimal, idiomatic implementations (**Python** and **TypeScript**) of an offline Local Notes & Code Search Assistant using Ollama (`nomic-embed-text` + `qwen2.5-coder:3b`) and SQLite, so we can run identical tests and benchmarks side-by-side and keep only the winner.

## Shared Contract (Identical Behavior in Both)
1. **CLI Commands:**
   - `index <dir> [--db <path>]` — Walks `<dir>` recursively, skips ignored/binary dirs (`.git`, `node_modules`, `.venv`, `__pycache__`, `dist`), reads UTF-8 text/code/markdown files (`.md`, `.txt`, `.py`, `.ts`, `.tsx`, `.js`, `.json`, `.sql`, `.yaml`, `.yml`, `.toml`), chunks by lines with overlap (`max_chars=800`, `overlap_lines=3`), embeds via Ollama `/api/embed` (`nomic-embed-text`), and upserts chunks into SQLite keyed by `(file_path, content_hash)` (skipping unchanged files cleanly!).
   - `ask "<question>" [--top-k 4] [--db <path>] [--model qwen2.5-coder:3b]` — Embeds question, ranks chunks by cosine similarity in SQLite, formats context with `[file:startLine-endLine]`, generates answer via Ollama `/api/generate`, prints answer + exact source citations.
   - `serve [--port 8000] [--db <path>]` — Starts local HTTP server with `GET /` (minimal 1-page search UI), `GET /health`, `POST /api/index`, `POST /api/ask`.
2. **SQLite Schema:**
   - `files (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, updated_at TEXT NOT NULL)`
   - `chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, file_path TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, content TEXT NOT NULL, embedding_json TEXT NOT NULL, FOREIGN KEY(file_path) REFERENCES files(path) ON DELETE CASCADE)`

## Failure Modes & Edge Cases (Tested in Both)
- **Ollama server offline / unreachable:** Fail fast with clear actionable message (`Start Ollama on http://127.0.0.1:11434`), exit non-zero cleanly (HTTP `503` in `serve`).
- **Missing or empty directory / empty question:** Clear validation error (`400` in `serve`, non-zero exit in CLI), never silently index nothing as success or crash.
- **Unchanged re-indexing:** Re-running `index` skips unchanged files by SHA-256 (`0` re-embeddings) and removes chunks for deleted files.
- **Binary / non-UTF-8 / oversized (>1 MB) files:** Skipped safely without crashing the whole index run.
- **Empty DB on `ask`:** Returns helpful message (`No indexed chunks found. Run index first.`) without calling `/api/generate`.
- **Zero-vector / dimension mismatch:** Guard cosine similarity against `norm == 0` (`return 0.0`) instead of `NaN`.

## Head-to-Head Scorecard Criteria
1. Test suite pass rate & speed (`pytest` vs `vitest`)
2. Cold CLI startup + index latency + query latency on RTX 3050
3. Code size (LOC), dependency footprint, and maintainability
