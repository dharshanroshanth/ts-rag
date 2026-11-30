import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { compareBaselineAndTuned, loadEvalDataset } from '../src/eval.js';

describe('AI retrieval & grounding eval suite', () => {
  it('hybrid retrieval + refusal gate outperforms dense baseline on 20-case benchmark', async () => {
    const corpusDir = path.resolve('eval/corpus');
    const dataset = loadEvalDataset(path.resolve('eval/dataset.json'));
    expect(dataset.cases).toHaveLength(20);

    const { baselineDense, tunedHybrid } = await compareBaselineAndTuned(corpusDir, dataset);

    // Hybrid + BM25 + minScore gate must measurably improve ranking, grounding, and refusal accuracy.
    expect(tunedHybrid.recallAt1).toBeGreaterThan(baselineDense.recallAt1);
    expect(tunedHybrid.mrr).toBeGreaterThan(baselineDense.mrr);
    expect(tunedHybrid.refusalAccuracy).toBeGreaterThan(baselineDense.refusalAccuracy);

    // Hard CI quality gates
    expect(tunedHybrid.recallAt1).toBeGreaterThanOrEqual(0.85);
    expect(tunedHybrid.recallAtK).toBe(1);
    expect(tunedHybrid.mrr).toBeGreaterThanOrEqual(0.9);
    expect(tunedHybrid.citationAccuracy).toBe(1);
    expect(tunedHybrid.factGroundingRate).toBe(1);
    expect(tunedHybrid.refusalAccuracy).toBe(1);
  });
});
