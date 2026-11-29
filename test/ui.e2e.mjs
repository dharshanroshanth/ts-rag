import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { chromium } from 'playwright';
import { createServer } from '../dist/server.js';

class FakeUILLM {
  async embed(texts) {
    return texts.map((t) => {
      const low = t.toLowerCase();
      return [
        Number(low.includes('retry') || low.includes('backoff')),
        Number(low.includes('postgres') || low.includes('timeout')),
        0.1,
      ];
    });
  }

  async generate() {
    return 'Retries use exponential backoff (200ms, 400ms, 800ms) [architecture.md:3-4].';
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ts-rag-e2e-'));
const dbPath = path.join(tmpDir, 'e2e.db');
const docsDir = path.resolve('sample-docs');
const server = createServer(dbPath, new FakeUILLM());

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const addr = server.address();
const port = typeof addr === 'object' && addr ? addr.port : 0;
const baseUrl = `http://127.0.0.1:${port}`;

let browser;
try {
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (err) => errors.push(`pageerror: ${err.message}`));
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(`console.error: ${msg.text()}`);
  });

  await page.goto(baseUrl, { waitUntil: 'domcontentloaded' });
  await page.fill('#dir', docsDir);
  await page.click('button:has-text("Index")');
  await page.waitForFunction(
    () => document.querySelector('#out')?.textContent?.includes('"totalChunks": 3'),
    { timeout: 10_000 },
  );

  await page.fill('#q', 'What is the retry policy?');
  await page.click('button:has-text("Ask")');
  await page.waitForFunction(
    () => document.querySelector('#out')?.textContent?.includes('exponential backoff'),
    { timeout: 10_000 },
  );

  const srcsText = await page.textContent('#srcs');
  assert.ok(srcsText && srcsText.includes('architecture.md:'), `Missing citation in #srcs: ${srcsText}`);
  assert.deepEqual(errors, [], `Unexpected browser errors: ${errors.join('; ')}`);
  console.log('Playwright Web UI E2E PASSED (0 console/page errors)');
} finally {
  if (browser) await browser.close();
  await new Promise((resolve) => server.close(() => resolve()));
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
