import http from 'node:http';
import { CHAT_MODEL, askQuestion, indexDirectory } from './engine.js';
import { type LLMClient, OllamaClient, OllamaUnavailableError } from './ollama.js';
import { VectorStore } from './store.js';

const MAX_JSON_BODY_BYTES = 64 * 1024;

const SECURITY_HEADERS: Record<string, string> = {
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'no-referrer',
};

const HTML_CSP =
  "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'";

class PayloadTooLargeError extends Error {
  constructor(limitBytes: number) {
    super(`Request body exceeds ${limitBytes} bytes.`);
    this.name = 'PayloadTooLargeError';
  }
}

const UI_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ts-rag · Local AI Search</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; background: #0f1115; color: #e6edf3; }
  input, button { padding: .6rem .8rem; border-radius: 6px; border: 1px solid #30363d; background: #161b22; color: #e6edf3; }
  button { background: #238636; border-color: #2ea043; cursor: pointer; font-weight: 600; }
  .row { display: flex; gap: .5rem; margin-bottom: 1rem; }
  .row input { flex: 1; }
  pre { white-space: pre-wrap; background: #161b22; padding: 1rem; border-radius: 8px; border: 1px solid #30363d; }
  .src { font-size: .85rem; color: #8b949e; margin-top: .4rem; }
</style>
</head>
<body>
  <h2>Local RAG Search (TypeScript + Node SQLite + Ollama)</h2>
  <div class="row">
    <input id="dir" placeholder="Folder path to index (e.g. ../sample-docs)" />
    <button id="index-btn" type="button">Index</button>
  </div>
  <div class="row">
    <input id="q" placeholder="Ask a question about your indexed files..." />
    <button id="ask-btn" type="button">Ask</button>
  </div>
  <pre id="out">Ready.</pre>
  <div id="srcs"></div>
<script>
async function doIndex() {
  const out = document.getElementById('out');
  out.textContent = 'Indexing...';
  const r = await fetch('/api/index', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ directory: document.getElementById('dir').value }) });
  out.textContent = JSON.stringify(await r.json(), null, 2);
}
async function doAsk() {
  const out = document.getElementById('out');
  const srcs = document.getElementById('srcs');
  out.textContent = 'Thinking...';
  srcs.replaceChildren();
  const r = await fetch('/api/ask', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ question: document.getElementById('q').value }) });
  const data = await r.json();
  if (!r.ok) { out.textContent = data.detail || JSON.stringify(data); return; }
  out.textContent = data.answer;
  const items = (data.sources || []).map((s) => {
    const row = document.createElement('div');
    row.className = 'src';
    const score = typeof s.score === 'number' ? s.score.toFixed(3) : '0.000';
    row.textContent = '[' + s.filePath + ':' + s.startLine + '-' + s.endLine + '] (score ' + score + ')';
    return row;
  });
  srcs.replaceChildren(...items);
}
document.getElementById('index-btn').addEventListener('click', doIndex);
document.getElementById('ask-btn').addEventListener('click', doAsk);
</script>
</body>
</html>`;

async function readJsonBody(
  req: http.IncomingMessage,
  maxBytes = MAX_JSON_BODY_BYTES,
): Promise<Record<string, unknown>> {
  const contentLength = Number(req.headers['content-length']);
  if (Number.isFinite(contentLength) && contentLength > maxBytes) {
    req.resume();
    throw new PayloadTooLargeError(maxBytes);
  }

  const chunks: Buffer[] = [];
  let totalBytes = 0;
  for await (const c of req) {
    const buf = Buffer.isBuffer(c) ? c : Buffer.from(c);
    totalBytes += buf.byteLength;
    if (totalBytes > maxBytes) {
      req.resume();
      throw new PayloadTooLargeError(maxBytes);
    }
    chunks.push(buf);
  }
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  if (!raw) return {};
  const parsed: unknown = JSON.parse(raw);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Request body must be a JSON object.');
  }
  return parsed as Record<string, unknown>;
}

function sendJson(
  res: http.ServerResponse,
  status: number,
  payload: unknown,
  closeConnection = false,
): void {
  res.writeHead(status, {
    ...SECURITY_HEADERS,
    'Content-Type': 'application/json',
    'Cache-Control': 'no-store',
    ...(closeConnection ? { Connection: 'close' } : {}),
  });
  res.end(JSON.stringify(payload));
}

export function createServer(dbPath = '.ts-rag.db', llm?: LLMClient): http.Server {
  const client = llm ?? new OllamaClient();

  return http.createServer(async (req, res) => {
    const url = req.url ?? '/';
    const method = req.method ?? 'GET';

    if (method === 'GET' && url === '/') {
      res.writeHead(200, {
        ...SECURITY_HEADERS,
        'Content-Type': 'text/html; charset=utf-8',
        'Content-Security-Policy': HTML_CSP,
      });
      res.end(UI_HTML);
      return;
    }

    const store = new VectorStore(dbPath);
    try {
      if (method === 'GET' && url === '/health') {
        sendJson(res, 200, { status: 'ok', chunks: store.chunkCount() });
        return;
      }

      if (method === 'POST' && url === '/api/index') {
        const body = await readJsonBody(req);
        const dir = typeof body.directory === 'string' ? body.directory : '';
        const stats = await indexDirectory(dir, store, client);
        sendJson(res, 200, stats);
        return;
      }

      if (method === 'POST' && url === '/api/ask') {
        const body = await readJsonBody(req);
        const question = typeof body.question === 'string' ? body.question : '';
        const topK = typeof body.top_k === 'number' ? body.top_k : 4;
        const model = typeof body.model === 'string' ? body.model : CHAT_MODEL;
        const result = await askQuestion(question, store, client, topK, undefined, model);
        sendJson(res, 200, result);
        return;
      }

      sendJson(res, 404, { detail: 'Not Found' });
    } catch (err) {
      if (err instanceof PayloadTooLargeError) {
        sendJson(res, 413, { detail: err.message }, true);
      } else if (err instanceof OllamaUnavailableError) {
        sendJson(res, 503, { detail: err.message });
      } else {
        sendJson(res, 400, { detail: err instanceof Error ? err.message : String(err) });
      }
    } finally {
      store.close();
    }
  });
}
