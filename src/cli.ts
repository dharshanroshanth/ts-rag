import { CHAT_MODEL, askQuestion, indexDirectory } from './engine.js';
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

    throw new Error('Usage: ts-rag <index|ask|serve> ...');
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
