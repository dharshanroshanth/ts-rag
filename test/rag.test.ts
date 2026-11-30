import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { chunkLines } from '../src/chunker.js';
import { askQuestion, indexDirectory } from '../src/engine.js';
import { type LLMClient, OllamaUnavailableError } from '../src/ollama.js';
import { createServer } from '../src/server.js';
import { VectorStore, cosineSimilarity } from '../src/store.js';

class FakeLLM implements LLMClient {
  embedCalls = 0;
  constructor(private readonly failConnect = false) {}

  async embed(texts: string[]): Promise<number[][]> {
    if (this.failConnect) throw new OllamaUnavailableError('Ollama offline');
    this.embedCalls += 1;
    return texts.map((t) => {
      const low = t.toLowerCase();
      return [
        Number(low.includes('retry') || low.includes('backoff')),
        Number(low.includes('postgres') || low.includes('dsn') || low.includes('timeout')),
        Number(low.includes('rollback') || low.includes('deploy')),
        0.1,
      ];
    });
  }

  async generate(prompt: string): Promise<string> {
    if (this.failConnect) throw new OllamaUnavailableError('Ollama offline');
    return `MockAnswer(${prompt.length} chars)`;
  }
}

describe('ts-rag', () => {
  it('chunks overlapping lines and handles a single oversized line', () => {
    const text = Array.from({ length: 24 }, (_, i) => `line ${i + 1}`).join('\n');
    const chunks = chunkLines('a.md', text, 40, 2);
    expect(chunks.length).toBeGreaterThan(2);
    expect(chunks[0]?.startLine).toBe(1);
    expect(chunks.at(-1)?.endLine).toBe(24);

    const longChunks = chunkLines('long.txt', 'x'.repeat(1500), 800, 3);
    expect(longChunks).toHaveLength(1);
  });

  it('guards cosine similarity on zero vectors and mismatched lengths', () => {
    expect(cosineSimilarity([], [])).toBe(0);
    expect(cosineSimilarity([1, 0], [1])).toBe(0);
    expect(cosineSimilarity([0, 0], [1, 2])).toBe(0);
    expect(cosineSimilarity([1, 0], [1, 0])).toBeCloseTo(1);
  });

  it('indexes, skips unchanged, ignores binaries, prunes deleted, and answers', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ts-rag-'));
    const docs = path.join(tmp, 'docs');
    fs.mkdirSync(docs);
    fs.writeFileSync(path.join(docs, 'retry.md'), 'Use exponential backoff for 503 retries.');
    fs.writeFileSync(path.join(docs, 'db.py'), 'STATEMENT_TIMEOUT_MS = 5000\n');
    fs.writeFileSync(path.join(docs, 'bad.txt'), Buffer.from([0x00, 0xff, 0xfe, 0x00]));
    fs.mkdirSync(path.join(docs, 'node_modules'));
    fs.writeFileSync(path.join(docs, 'node_modules', 'skip.js'), "console.log('ignored')");

    const store = new VectorStore(path.join(tmp, 'test.db'));
    const llm = new FakeLLM();
    try {
      const s1 = await indexDirectory(docs, store, llm);
      expect(s1.indexedFiles).toBe(2);
      expect(s1.skippedUnreadable).toBe(1);
      expect(llm.embedCalls).toBe(2);

      const s2 = await indexDirectory(docs, store, llm);
      expect(s2.indexedFiles).toBe(0);
      expect(s2.skippedUnchanged).toBe(2);
      expect(llm.embedCalls).toBe(2);

      fs.unlinkSync(path.join(docs, 'db.py'));
      const s3 = await indexDirectory(docs, store, llm);
      expect(s3.prunedFiles).toBe(1);
      expect(s3.totalChunks).toBe(1);

      const ans = await askQuestion('How do retries work?', store, llm, 1);
      expect(ans.sources[0]?.filePath).toBe('retry.md');
      expect(ans.answer).toContain('MockAnswer');
    } finally {
      store.close();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('handles failure modes and HTTP error codes cleanly', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ts-rag-api-'));
    const store = new VectorStore(path.join(tmp, 'empty.db'));
    const llm = new FakeLLM();
    try {
      const emptyRes = await askQuestion('anything?', store, llm);
      expect(emptyRes.answer).toContain('No indexed chunks');
      await expect(askQuestion('   ', store, llm)).rejects.toThrow();
      await expect(indexDirectory(path.join(tmp, 'missing'), store, llm)).rejects.toThrow();
    } finally {
      store.close();
    }

    const server = createServer(path.join(tmp, 'api.db'), new FakeLLM(true));
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;
    try {
      const h = await fetch(`http://127.0.0.1:${port}/health`);
      expect(h.status).toBe(200);
      expect(h.headers.get('x-content-type-options')).toBe('nosniff');
      expect(h.headers.get('x-frame-options')).toBe('DENY');

      const ui = await fetch(`http://127.0.0.1:${port}/`);
      expect(ui.status).toBe(200);
      expect(ui.headers.get('content-security-policy')).toContain("frame-ancestors 'none'");
      const html = await ui.text();
      expect(html).not.toContain('innerHTML');

      const oversized = await fetch(`http://127.0.0.1:${port}/api/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: 'a'.repeat(70_000) }),
      });
      expect(oversized.status).toBe(413);

      fs.writeFileSync(path.join(tmp, 'hello.md'), 'hello');
      const idx = await fetch(`http://127.0.0.1:${port}/api/index`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directory: tmp }),
      });
      expect(idx.status).toBe(503);

      const badAsk = await fetch(`http://127.0.0.1:${port}/api/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: '   ' }),
      });
      expect(badAsk.status).toBe(400);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});
