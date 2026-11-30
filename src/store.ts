import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { TextChunk } from './chunker.js';

export interface RankedChunk {
  filePath: string;
  startLine: number;
  endLine: number;
  content: string;
  score: number;
}

export type RetrievalMode = 'dense' | 'hybrid';

export interface SearchOptions {
  mode?: RetrievalMode;
  queryText?: string;
  vectorWeight?: number;
  minScore?: number;
  minLexicalScore?: number;
  minMatchedTerms?: number;
  minDenseFallback?: number;
}

const STOPWORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'her', 'was', 'one', 'our',
  'out', 'has', 'had', 'how', 'what', 'when', 'where', 'which', 'who', 'why', 'this', 'that',
  'with', 'from', 'into', 'your', 'does', 'must', 'used', 'using', 'ts', 'md', 'py',
  'is', 'in', 'on', 'to', 'of', 'as', 'at', 'by', 'or', 'an', 'it', 'be', 'do', 'if',
]);

export function tokenizeForSearch(text: string): string[] {
  const expanded = text.replace(/([a-z0-9])([A-Z])/g, '$1 $2').toLowerCase();
  const rawTokens = expanded.match(/[a-z0-9_]+(?:[.-][a-z0-9_]+)*/g) ?? [];
  const out: string[] = [];
  for (const tok of rawTokens) {
    if (tok.length < 2 || STOPWORDS.has(tok)) continue;
    out.push(tok);
    const parts = tok.split(/[_.\/-]+/).filter((p) => p.length >= 2 && !STOPWORDS.has(p));
    if (parts.length > 1) {
      for (const p of parts) out.push(p);
    }
  }
  return out;
}

function computeBm25Scores(
  queryTokens: string[],
  docs: string[],
): Array<{ score: number; matchedTerms: number }> {
  if (queryTokens.length === 0 || docs.length === 0) {
    return docs.map(() => ({ score: 0, matchedTerms: 0 }));
  }
  const uniqueQuery = [...new Set(queryTokens)];
  const tokenizedDocs = docs.map((d) => tokenizeForSearch(d));
  const avgLen =
    tokenizedDocs.reduce((acc, d) => acc + d.length, 0) / Math.max(1, tokenizedDocs.length);
  const k1 = 1.5;
  const b = 0.75;

  const df = new Map<string, number>();
  for (const qt of uniqueQuery) {
    let count = 0;
    for (const dt of tokenizedDocs) {
      if (dt.includes(qt)) count += 1;
    }
    df.set(qt, count);
  }

  return tokenizedDocs.map((dt) => {
    if (dt.length === 0) return { score: 0, matchedTerms: 0 };
    const tf = new Map<string, number>();
    for (const t of dt) tf.set(t, (tf.get(t) ?? 0) + 1);

    let score = 0;
    let matchedTerms = 0;
    for (const qt of uniqueQuery) {
      const freq = tf.get(qt) ?? 0;
      if (freq === 0) continue;
      matchedTerms += 1;
      const docFreq = df.get(qt) ?? 0;
      const idf = Math.log(1 + (docs.length - docFreq + 0.5) / (docFreq + 0.5));
      const denom = freq + k1 * (1 - b + b * (dt.length / Math.max(1, avgLen)));
      score += idf * ((freq * (k1 + 1)) / denom);
    }
    // Bounded saturation keeps irrelevant docs near 0 instead of inflating by max-norm.
    return { score: score / (score + 2.0), matchedTerms };
  });
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

export class VectorStore {
  private readonly db: DatabaseSync;

  constructor(dbPath: string) {
    if (dbPath !== ':memory:') {
      fs.mkdirSync(path.dirname(path.resolve(dbPath)), { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    this.db.exec('PRAGMA foreign_keys = ON;');
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS files (
        path TEXT PRIMARY KEY,
        sha256 TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_path TEXT NOT NULL,
        start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL,
        content TEXT NOT NULL,
        embedding_json TEXT NOT NULL,
        FOREIGN KEY(file_path) REFERENCES files(path) ON DELETE CASCADE
      );
    `);
  }

  close(): void {
    this.db.close();
  }

  getFileHash(filePath: string): string | null {
    const row = this.db.prepare('SELECT sha256 FROM files WHERE path = ?').get(filePath) as
      | { sha256: string }
      | undefined;
    return row ? row.sha256 : null;
  }

  upsertFile(
    filePath: string,
    sha256: string,
    chunks: TextChunk[],
    embeddings: number[][],
  ): void {
    if (chunks.length !== embeddings.length) {
      throw new Error('Chunk and embedding counts must match.');
    }
    const now = new Date().toISOString();
    this.db.exec('BEGIN');
    try {
      this.db.prepare('DELETE FROM chunks WHERE file_path = ?').run(filePath);
      this.db
        .prepare(
          `INSERT INTO files (path, sha256, updated_at) VALUES (?, ?, ?)
           ON CONFLICT(path) DO UPDATE SET sha256 = excluded.sha256, updated_at = excluded.updated_at`,
        )
        .run(filePath, sha256, now);

      const ins = this.db.prepare(
        'INSERT INTO chunks (file_path, start_line, end_line, content, embedding_json) VALUES (?, ?, ?, ?, ?)',
      );
      for (let i = 0; i < chunks.length; i++) {
        const c = chunks[i]!;
        const emb = embeddings[i]!;
        ins.run(c.filePath, c.startLine, c.endLine, c.content, JSON.stringify(emb));
      }
      this.db.exec('COMMIT');
    } catch (err) {
      this.db.exec('ROLLBACK');
      throw err;
    }
  }

  pruneMissingFiles(activePaths: Set<string>): number {
    const rows = this.db.prepare('SELECT path FROM files').all() as Array<{ path: string }>;
    const stale = rows.map((r) => r.path).filter((p) => !activePaths.has(p));
    if (stale.length === 0) return 0;
    const del = this.db.prepare('DELETE FROM files WHERE path = ?');
    this.db.exec('BEGIN');
    try {
      for (const p of stale) del.run(p);
      this.db.exec('COMMIT');
    } catch (err) {
      this.db.exec('ROLLBACK');
      throw err;
    }
    return stale.length;
  }

  chunkCount(): number {
    const row = this.db.prepare('SELECT COUNT(*) AS cnt FROM chunks').get() as { cnt: number };
    return Number(row.cnt);
  }

  search(queryEmbedding: number[], topK = 4, options: SearchOptions = {}): RankedChunk[] {
    const rows = this.db
      .prepare('SELECT file_path, start_line, end_line, content, embedding_json FROM chunks')
      .all() as Array<{
      file_path: string;
      start_line: number;
      end_line: number;
      content: string;
      embedding_json: string;
    }>;

    const queryText = options.queryText?.trim() ?? '';
    const mode: RetrievalMode = options.mode ?? (queryText ? 'hybrid' : 'dense');
    const vectorWeight = options.vectorWeight ?? 0.55;
    const minScore = options.minScore ?? 0;
    const minLexicalScore = options.minLexicalScore ?? 0;
    const minMatchedTerms = options.minMatchedTerms ?? 0;
    const minDenseFallback = options.minDenseFallback ?? 1.0;

    const lexicalResults =
      mode === 'hybrid' && queryText
        ? computeBm25Scores(
            tokenizeForSearch(queryText),
            rows.map((r) => `${r.file_path}\n${r.content}`),
          )
        : rows.map(() => ({ score: 0, matchedTerms: 0 }));

    const scored: RankedChunk[] = [];
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i]!;
      const dense = Math.max(
        0,
        cosineSimilarity(queryEmbedding, JSON.parse(r.embedding_json) as number[]),
      );
      const lex = lexicalResults[i] ?? { score: 0, matchedTerms: 0 };
      const score =
        mode === 'hybrid' ? vectorWeight * dense + (1 - vectorWeight) * lex.score : dense;

      const passesLexicalOrDenseFallback =
        mode !== 'hybrid' ||
        (minLexicalScore <= 0 && minMatchedTerms <= 0) ||
        (lex.score >= minLexicalScore && lex.matchedTerms >= minMatchedTerms) ||
        dense >= minDenseFallback;

      if (score >= minScore && passesLexicalOrDenseFallback) {
        scored.push({
          filePath: r.file_path,
          startLine: r.start_line,
          endLine: r.end_line,
          content: r.content,
          score,
        });
      }
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, Math.max(1, topK));
  }
}
