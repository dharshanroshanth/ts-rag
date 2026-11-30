import fs from 'node:fs';
import { performance } from 'node:perf_hooks';
import { askQuestion, indexDirectory } from './engine.js';
import type { LLMClient } from './ollama.js';
import { type RetrievalMode, VectorStore, tokenizeForSearch } from './store.js';

export interface EvalCase {
  id: string;
  question: string;
  expectedFile: string | null;
  expectedTerms: string[];
  expectRefusal: boolean;
}

export interface EvalDataset {
  version: string;
  description: string;
  cases: EvalCase[];
}

export interface EvalCaseResult {
  id: string;
  expectedFile: string | null;
  retrievedFiles: string[];
  topScore: number;
  refused: boolean;
  hitAt1: boolean;
  hitAtK: boolean;
  reciprocalRank: number;
  citedExpectedFile: boolean;
  factsGrounded: boolean;
  refusalCorrect: boolean;
  latencyMs: number;
}

export interface EvalSummary {
  mode: RetrievalMode;
  minScore: number;
  topK: number;
  totalCases: number;
  answerableCases: number;
  refusalCases: number;
  recallAt1: number;
  recallAtK: number;
  mrr: number;
  citationAccuracy: number;
  factGroundingRate: number;
  refusalAccuracy: number;
  p50Ms: number;
  p95Ms: number;
  cases: EvalCaseResult[];
}

export interface EvalComparison {
  baselineDense: EvalSummary;
  tunedHybrid: EvalSummary;
}

const TOPIC_GROUPS: string[][] = [
  ['auth', 'password', 'scrypt', 'cookie', 'session', 'csrf', 'origin', 'header', 'headers'],
  ['rate', 'limit', '429', 'ssrf', 'loopback', 'private', 'ip', 'retry'],
  ['latency', 'slo', 'p95', 'pagerduty', 'alert', '5xx', 'logging', 'json'],
  ['incident', 'deadlock', 'lock', 'advisory', 'rollback', 'redis', 'health'],
  ['retry', 'backoff', '502', '503', '504', 'idempotency', 'sha', '256', 'migration'],
  ['pool', 'timeout', 'statement', 'dsn', 'postgresql', 'postgres', 'sslmode'],
  ['deploy', 'deployment', 'secret', 'vercel', 'security', 'nosniff', 'hsts', 'deny'],
  ['stripe', 'billing', 'aws', 'credit', 'card', 'helm', 'kafka', 'kubernetes', 'ceo', 'street'],
];

/**
 * Deterministic topic-cluster embedding + context-grounded generator for repeatable offline CI evals.
 * Uses whole-token matching + orthogonal domain dimensions so out-of-scope queries produce realistic low cosine.
 */
export class BenchmarkLLMClient implements LLMClient {
  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((text) => {
      const tokens = new Set(tokenizeForSearch(text));
      const vec = TOPIC_GROUPS.map((keywords) => {
        let hits = 0;
        for (const kw of keywords) {
          if (tokens.has(kw)) hits += 1;
        }
        return hits > 0 ? 0.3 + Math.min(0.6, hits * 0.15) : 0;
      });
      // Deterministic tiny noise floor so off-topic queries without shared topic tokens keep cosine ~0.0-0.18.
      let h = 0;
      for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) % 997;
      for (let d = 0; d < 8; d++) {
        vec.push(Math.sin(h + d * 1.7) * 0.06);
      }
      return vec;
    });
  }

  async generate(prompt: string): Promise<string> {
    const marker = 'Context:\n';
    const start = prompt.indexOf(marker);
    const end = prompt.indexOf('\n\nQuestion:');
    if (start === -1 || end === -1 || end <= start) {
      return 'Insufficient context.';
    }
    const context = prompt.slice(start + marker.length, end).trim();
    const headerMatch = context.match(/\[[^\]]+\]/);
    const citation = headerMatch ? headerMatch[0] : '';
    return `Based on ${citation}:\n${context}`;
  }
}

export function loadEvalDataset(datasetPath: string): EvalDataset {
  const raw = fs.readFileSync(datasetPath, 'utf8');
  return JSON.parse(raw) as EvalDataset;
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return Number((sorted[idx] ?? 0).toFixed(3));
}

export async function runEvalSuite(
  corpusDir: string,
  dataset: EvalDataset,
  llm: LLMClient = new BenchmarkLLMClient(),
  options: { mode?: RetrievalMode; minScore?: number; topK?: number; vectorWeight?: number } = {},
): Promise<EvalSummary> {
  const mode: RetrievalMode = options.mode ?? 'hybrid';
  const minScore = options.minScore ?? (mode === 'hybrid' ? 0.2 : 0);
  const topK = options.topK ?? 3;
  const vectorWeight = options.vectorWeight ?? 0.55;

  const store = new VectorStore(':memory:');
  try {
    await indexDirectory(corpusDir, store, llm);

    const caseResults: EvalCaseResult[] = [];
    for (const c of dataset.cases) {
      const t0 = performance.now();
      const res = await askQuestion(c.question, store, llm, topK, undefined, undefined, {
        mode,
        minScore,
        vectorWeight,
      });
      const latencyMs = Number((performance.now() - t0).toFixed(3));

      const retrievedFiles = res.sources.map((s) => s.filePath);
      const topScore = res.sources[0]?.score ?? 0;
      const refused = Boolean(res.refused);

      if (c.expectRefusal) {
        const refusalCorrect = refused && retrievedFiles.length === 0;
        caseResults.push({
          id: c.id,
          expectedFile: c.expectedFile,
          retrievedFiles,
          topScore: Number(topScore.toFixed(4)),
          refused,
          hitAt1: false,
          hitAtK: false,
          reciprocalRank: 0,
          citedExpectedFile: false,
          factsGrounded: false,
          refusalCorrect,
          latencyMs,
        });
        continue;
      }

      const rankIdx = c.expectedFile ? retrievedFiles.indexOf(c.expectedFile) : -1;
      const hitAt1 = rankIdx === 0;
      const hitAtK = rankIdx >= 0;
      const reciprocalRank = rankIdx >= 0 ? 1 / (rankIdx + 1) : 0;
      const citedExpectedFile = Boolean(c.expectedFile && res.answer.includes(`[${c.expectedFile}:`));
      const answerLow = res.answer.toLowerCase();
      const factsGrounded =
        c.expectedTerms.length === 0 ||
        c.expectedTerms.every((term) => answerLow.includes(term.toLowerCase()));

      caseResults.push({
        id: c.id,
        expectedFile: c.expectedFile,
        retrievedFiles,
        topScore: Number(topScore.toFixed(4)),
        refused,
        hitAt1,
        hitAtK,
        reciprocalRank,
        citedExpectedFile,
        factsGrounded,
        refusalCorrect: !refused,
        latencyMs,
      });
    }

    const answerable = caseResults.filter((_, idx) => !dataset.cases[idx]?.expectRefusal);
    const refusals = caseResults.filter((_, idx) => Boolean(dataset.cases[idx]?.expectRefusal));
    const latencies = caseResults.map((r) => r.latencyMs);

    const avg = (items: number[]) =>
      items.length === 0 ? 0 : Number((items.reduce((a, b) => a + b, 0) / items.length).toFixed(4));

    return {
      mode,
      minScore,
      topK,
      totalCases: caseResults.length,
      answerableCases: answerable.length,
      refusalCases: refusals.length,
      recallAt1: avg(answerable.map((r) => (r.hitAt1 ? 1 : 0))),
      recallAtK: avg(answerable.map((r) => (r.hitAtK ? 1 : 0))),
      mrr: avg(answerable.map((r) => r.reciprocalRank)),
      citationAccuracy: avg(answerable.map((r) => (r.citedExpectedFile ? 1 : 0))),
      factGroundingRate: avg(answerable.map((r) => (r.factsGrounded ? 1 : 0))),
      refusalAccuracy: avg(refusals.map((r) => (r.refusalCorrect ? 1 : 0))),
      p50Ms: percentile(latencies, 50),
      p95Ms: percentile(latencies, 95),
      cases: caseResults,
    };
  } finally {
    store.close();
  }
}

export async function compareBaselineAndTuned(
  corpusDir: string,
  dataset: EvalDataset,
  llm: LLMClient = new BenchmarkLLMClient(),
  topK = 3,
): Promise<EvalComparison> {
  const baselineDense = await runEvalSuite(corpusDir, dataset, llm, {
    mode: 'dense',
    minScore: 0,
    topK,
  });
  const tunedHybrid = await runEvalSuite(corpusDir, dataset, llm, {
    mode: 'hybrid',
    minScore: 0.35,
    vectorWeight: 0.55,
    topK,
  });
  return { baselineDense, tunedHybrid };
}
