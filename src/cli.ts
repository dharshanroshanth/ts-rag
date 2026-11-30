import path from 'node:path';
import { CHAT_MODEL, askQuestion, indexDirectory } from './engine.js';
import { BenchmarkLLMClient, compareBaselineAndTuned, loadEvalDataset } from './eval.js';
import { OllamaClient } from './ollama.js';
import { createServer } from './server.js';
import { VectorStore } from './store.js';

function readFlag(args: string[], flag: string, fallback: string): string {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length) return args[idx + 1] ?? fallback;
  return fallback;
}

async function main(): Promise<number> {
  const [, , cmd, ...rest] = process.argv;
  const dbPath = readFlag(rest, '--db', '.ts-rag.db');
  const llm = new OllamaClient();

  if (cmd === 'serve') {
    const port = Number(readFlag(rest, '--port', '8001'));
    const server = createServer(dbPath, llm);
    server.listen(port, '127.0.0.1', () => {
      console.log(`ts-rag listening on http://127.0.0.1:${port}`);
    });
    return 0;
  }

  if (cmd === 'eval') {
    const corpusDir = path.resolve(readFlag(rest, '--corpus', 'eval/corpus'));
    const datasetPath = path.resolve(readFlag(rest, '--dataset', 'eval/dataset.json'));
    const topK = Number(readFlag(rest, '--top-k', '3'));
    const useOllama = rest.includes('--ollama');
    const verbose = rest.includes('--verbose') || useOllama;
    const dataset = loadEvalDataset(datasetPath);
    const evalClient = useOllama ? llm : new BenchmarkLLMClient();
    const report = await compareBaselineAndTuned(
      corpusDir,
      dataset,
      evalClient,
      topK,
      verbose
        ? (r, idx, total, mode) => {
            const status =
              r.expectedFile === null
                ? `refusal=${r.refusalCorrect ? 'PASS' : 'FAIL'} (top=${r.retrievedFiles[0] ?? 'none'}, score=${r.topScore})`
                : `hit@1=${r.hitAt1 ? 'YES' : 'NO'} cited=${r.citedExpectedFile ? 'YES' : 'NO'} facts=${r.factsGrounded ? 'YES' : 'NO'} (${r.retrievedFiles[0] ?? 'none'})`;
            console.error(`[${mode} ${idx}/${total}] ${r.id} -> ${status} [${r.latencyMs}ms]`);
            if (r.expectedFile !== null && (!r.citedExpectedFile || !r.factsGrounded) && r.answerPreview) {
              console.error(`   preview: ${r.answerPreview}`);
            }
          }
        : undefined,
    );
    const stripCases = (s: typeof report.baselineDense) => ({
      mode: s.mode,
      minScore: s.minScore,
      topK: s.topK,
      totalCases: s.totalCases,
      recallAt1: s.recallAt1,
      recallAtK: s.recallAtK,
      mrr: s.mrr,
      citationAccuracy: s.citationAccuracy,
      factGroundingRate: s.factGroundingRate,
      refusalAccuracy: s.refusalAccuracy,
      p50Ms: s.p50Ms,
      p95Ms: s.p95Ms,
    });
    console.log(
      JSON.stringify(
        {
          runner: useOllama ? 'ollama' : 'offline-benchmark',
          baselineDense: stripCases(report.baselineDense),
          tunedHybrid: stripCases(report.tunedHybrid),
        },
        null,
        2,
      ),
    );
    return 0;
  }

  const target = rest.find((a) => !a.startsWith('--'));
  const store = new VectorStore(dbPath);
  try {
    if (cmd === 'index') {
      if (!target) throw new Error('Usage: ts-rag index <directory> [--db <path>]');
      const stats = await indexDirectory(target, store, llm);
      console.log(JSON.stringify(stats));
      return 0;
    }

    if (cmd === 'ask') {
      if (!target) throw new Error('Usage: ts-rag ask "<question>" [--top-k 4] [--db <path>]');
      const topK = Number(readFlag(rest, '--top-k', '4'));
      const model = readFlag(rest, '--model', CHAT_MODEL);
      const res = await askQuestion(target, store, llm, topK, undefined, model);
      console.log(res.answer);
      if (res.sources.length > 0) {
        console.log('\nSources:');
        for (const s of res.sources) {
          console.log(`- ${s.filePath}:${s.startLine}-${s.endLine} (score=${s.score.toFixed(3)})`);
        }
      }
      return 0;
    }

    throw new Error('Usage: ts-rag <index|ask|serve|eval> ...');
  } catch (err) {
    console.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
    return 1;
  } finally {
    store.close();
  }
}

main().then((code) => {
  if (code !== 0) process.exit(code);
});
