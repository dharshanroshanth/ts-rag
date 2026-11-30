export class OllamaUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'OllamaUnavailableError';
  }
}

export interface LLMClient {
  embed(texts: string[], model?: string): Promise<number[][]>;
  generate(prompt: string, model?: string): Promise<string>;
}

export class OllamaClient implements LLMClient {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;

  constructor(baseUrl?: string, timeoutMs = 60_000) {
    this.baseUrl = (baseUrl ?? process.env.OLLAMA_HOST ?? 'http://127.0.0.1:11434').replace(/\/+$/, '');
    this.timeoutMs = timeoutMs;
  }

  private async post<T>(apiPath: string, payload: Record<string, unknown>): Promise<T> {
    let resp: Response;
    try {
      resp = await fetch(`${this.baseUrl}${apiPath}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes('aborted') || msg.includes('Timeout')) {
        throw new OllamaUnavailableError(`Ollama timed out calling ${apiPath} at ${this.baseUrl}.`);
      }
      throw new OllamaUnavailableError(
        `Cannot reach Ollama at ${this.baseUrl}. Start it with \`ollama serve\`.`,
      );
    }

    if (!resp.ok) {
      const body = await resp.text();
      throw new OllamaUnavailableError(`Ollama returned HTTP ${resp.status} on ${apiPath}: ${body}`);
    }
    return (await resp.json()) as T;
  }

  async embed(texts: string[], model = 'nomic-embed-text'): Promise<number[][]> {
    if (texts.length === 0) return [];
    const data = await this.post<{ embeddings?: unknown }>('/api/embed', { model, input: texts });
    if (!Array.isArray(data.embeddings) || data.embeddings.length !== texts.length) {
      throw new OllamaUnavailableError('Unexpected /api/embed response shape from Ollama.');
    }
    return data.embeddings as number[][];
  }

  async generate(prompt: string, model = 'qwen2.5-coder:3b'): Promise<string> {
    const data = await this.post<{ response?: unknown }>('/api/generate', {
      model,
      prompt,
      stream: false,
      options: {
        temperature: 0,
        num_predict: 256,
      },
    });
    if (typeof data.response !== 'string') {
      throw new OllamaUnavailableError('Unexpected /api/generate response shape from Ollama.');
    }
    return data.response.trim();
  }
}
