import path from 'node:path';
import { chunkLines, iterSourceFiles, readUtf8Safe, sha256Text } from './chunker.js';
import type { LLMClient } from './ollama.js';
import { type RankedChunk, type RetrievalMode, VectorStore } from './store.js';

export const EMBED_MODEL = 'nomic-embed-text';
export const CHAT_MODEL = 'qwen2.5-coder:3b';
export const DEFAULT_MIN_SCORE = 0.08;
export const DEFAULT_REFUSAL_MESSAGE =
  'Insufficient relevant context in indexed files to answer safely.';

export interface IndexStats {
  indexedFiles: number;
  skippedUnchanged: number;
  skippedUnreadable: number;
  prunedFiles: number;
  totalChunks: number;
}

export interface AnswerResult {
  answer: string;
  sources: RankedChunk[];
  refused?: boolean;
}

export interface AskOptions {
  mode?: RetrievalMode;
  minScore?: number;
  vectorWeight?: number;
}

export async function indexDirectory(
  rootDir: string,
  store: VectorStore,
  llm: LLMClient,
  embedModel = EMBED_MODEL,
): Promise<IndexStats> {
  const root = path.resolve(rootDir);
  const files = iterSourceFiles(root);
  const activePaths = new Set<string>();
  let indexedFiles = 0;
  let skippedUnchanged = 0;
  let skippedUnreadable = 0;

  for (const fullPath of files) {
    const rel = path.relative(root, fullPath).split(path.sep).join('/');
    const text = readUtf8Safe(fullPath);
    if (text === null) {
      skippedUnreadable += 1;
      continue;
    }

    activePaths.add(rel);
    const digest = sha256Text(text);
    if (store.getFileHash(rel) === digest) {
      skippedUnchanged += 1;
      continue;
    }

    const chunks = chunkLines(rel, text);
    const embeddings =
      chunks.length > 0 ? await llm.embed(chunks.map((c) => c.content), embedModel) : [];
    store.upsertFile(rel, digest, chunks, embeddings);
    indexedFiles += 1;
  }

  const prunedFiles = store.pruneMissingFiles(activePaths);
  return {
    indexedFiles,
    skippedUnchanged,
    skippedUnreadable,
    prunedFiles,
    totalChunks: store.chunkCount(),
  };
}

export async function askQuestion(
  question: string,
  store: VectorStore,
  llm: LLMClient,
  topK = 4,
  embedModel = EMBED_MODEL,
  chatModel = CHAT_MODEL,
  options: AskOptions = {},
): Promise<AnswerResult> {
  const cleanQ = question.trim();
  if (!cleanQ) {
    throw new Error('Question must not be empty.');
  }
  if (store.chunkCount() === 0) {
    return { answer: 'No indexed chunks found. Run index first.', sources: [], refused: true };
  }

  const [queryEmb] = await llm.embed([cleanQ], embedModel);
  if (!queryEmb) {
    throw new Error('Failed to embed question.');
  }
  const matches = store.search(queryEmb, topK, {
    mode: options.mode ?? 'hybrid',
    queryText: cleanQ,
    vectorWeight: options.vectorWeight ?? 0.55,
    minScore: options.minScore ?? DEFAULT_MIN_SCORE,
  });

  if (matches.length === 0) {
    return { answer: DEFAULT_REFUSAL_MESSAGE, sources: [], refused: true };
  }

  const context = matches
    .map((m) => `[${m.filePath}:${m.startLine}-${m.endLine}]\n${m.content}`)
    .join('\n\n');
  const prompt =
    'Answer the question strictly using the provided context snippets. ' +
    'Cite exact [file:start-end] sources. If the context does not contain the answer, say so.\n\n' +
    `Context:\n${context}\n\nQuestion: ${cleanQ}\nAnswer:`;

  const answer = await llm.generate(prompt, chatModel);
  return { answer, sources: matches, refused: false };
}
