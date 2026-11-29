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

  search(queryEmbedding: number[], topK = 4): RankedChunk[] {
    const rows = this.db
      .prepare('SELECT file_path, start_line, end_line, content, embedding_json FROM chunks')
      .all() as Array<{
      file_path: string;
      start_line: number;
      end_line: number;
      content: string;
      embedding_json: string;
    }>;

    const scored: RankedChunk[] = rows.map((r) => ({
      filePath: r.file_path,
      startLine: r.start_line,
      endLine: r.end_line,
      content: r.content,
      score: cosineSimilarity(queryEmbedding, JSON.parse(r.embedding_json) as number[]),
    }));
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, Math.max(1, topK));
  }
}
