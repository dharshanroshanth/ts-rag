import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export const ALLOWED_EXTENSIONS = new Set([
  '.md', '.txt', '.py', '.ts', '.tsx', '.js', '.jsx',
  '.json', '.sql', '.yaml', '.yml', '.toml', '.rs', '.go',
]);

export const IGNORED_DIRS = new Set([
  '.git', 'node_modules', '.venv', 'venv', '__pycache__', 'dist', 'build', '.next',
]);

export const MAX_FILE_BYTES = 1_048_576; // 1 MiB

export interface TextChunk {
  filePath: string;
  startLine: number;
  endLine: number;
  content: string;
}

export function iterSourceFiles(rootDir: string): string[] {
  const root = path.resolve(rootDir);
  if (!fs.existsSync(root) || !fs.statSync(root).isDirectory()) {
    throw new Error(`Directory does not exist: ${rootDir}`);
  }

  const out: string[] = [];
  function walk(dir: string): void {
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (!IGNORED_DIRS.has(entry.name)) walk(full);
        continue;
      }
      if (!entry.isFile()) continue;
      if (!ALLOWED_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) continue;
      if (fs.statSync(full).size > MAX_FILE_BYTES) continue;
      out.push(full);
    }
  }
  walk(root);
  return out;
}

export function readUtf8Safe(filePath: string): string | null {
  const raw = fs.readFileSync(filePath);
  if (raw.includes(0)) return null;
  try {
    const decoder = new TextDecoder('utf-8', { fatal: true });
    return decoder.decode(raw);
  } catch {
    return null;
  }
}

export function sha256Text(text: string): string {
  return crypto.createHash('sha256').update(text, 'utf8').digest('hex');
}

export function chunkLines(
  filePath: string,
  text: string,
  maxChars = 800,
  overlapLines = 3,
): TextChunk[] {
  if (!text.trim()) return [];
  const lines = text.split(/\r?\n/);
  const chunks: TextChunk[] = [];
  let idx = 0;

  while (idx < lines.length) {
    const curLines: string[] = [];
    let curLen = 0;
    let end = idx;

    while (end < lines.length) {
      const line = lines[end] ?? '';
      const added = line.length + (curLines.length > 0 ? 1 : 0);
      if (curLines.length > 0 && curLen + added > maxChars) break;
      curLines.push(line);
      curLen += added;
      end += 1;
    }

    const content = curLines.join('\n').trim();
    if (content) {
      chunks.push({
        filePath,
        startLine: idx + 1,
        endLine: end,
        content,
      });
    }

    if (end >= lines.length) break;
    // Advance at least 1 line so a single long line never loops infinitely.
    idx = Math.max(idx + 1, end - overlapLines);
  }

  return chunks;
}
