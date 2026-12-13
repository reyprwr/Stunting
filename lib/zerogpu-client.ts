import { Client } from '@gradio/client';
import { AnalysisError } from './stunting-pipeline';
import type { IndoBertRecordPrediction } from './stunting-pipeline';

const BATCH_SIZE = 32;
const MAX_NOTE_LENGTH = 4000;

function normalizeSpaceReference(space: string): string {
  const value = space.trim();
  if (/^[\w.-]+\/[\w.-]+$/.test(value)) return value;

  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw new AnalysisError('Konfigurasi NEXT_PUBLIC_ZEROGPU_SPACE tidak valid.');
  }
  if (url.protocol !== 'https:' || !url.hostname.endsWith('.hf.space')) {
    throw new AnalysisError('Space IndoBERT harus berupa Hugging Face Space dengan HTTPS.');
  }
  return url.toString().replace(/\/+$/, '');
}

function isAbortError(signal: AbortSignal): boolean {
  return signal.aborted;
}

export async function predictOnZeroGpu(
  space: string,
  notes: string[],
  signal: AbortSignal,
  onProgress: (completed: number, total: number) => void
): Promise<IndoBertRecordPrediction[]> {
  if (notes.some(note => note.length > MAX_NOTE_LENGTH)) {
    throw new AnalysisError(`Setiap catatan yang dikirim ke IndoBERT dibatasi ${MAX_NOTE_LENGTH} karakter. Periksa dan ringkas catatan terlebih dahulu.`);
  }
  if (!notes.length) return [];

  const client = await Client.connect(normalizeSpaceReference(space));
  const predictions: IndoBertRecordPrediction[] = [];
  try {
    if (isAbortError(signal)) throw new AnalysisError('Analisis dibatalkan.');

    const totalBatches = Math.ceil(notes.length / BATCH_SIZE);
    for (let start = 0; start < notes.length; start += BATCH_SIZE) {
      if (isAbortError(signal)) throw new AnalysisError('Analisis dibatalkan.');
      const batch = notes.slice(start, start + BATCH_SIZE);
      const job = client.submit('/predict', [batch]);
      const cancelJob = () => { void job.cancel().catch(() => undefined); };
      signal.addEventListener('abort', cancelJob, { once: true });

      let output: unknown[] | null = null;
      try {
        for await (const event of job) {
          if (isAbortError(signal)) throw new AnalysisError('Analisis dibatalkan.');
          if (event.type === 'status' && event.stage === 'error') {
            throw new AnalysisError(`Space IndoBERT gagal memproses permintaan: ${String(event.message ?? 'galat tidak diketahui')}`);
          }
          if (event.type === 'data') output = event.data;
        }
      } finally {
        signal.removeEventListener('abort', cancelJob);
      }

      const batchResult = output?.length === 1 ? output[0] : null;
      if (!Array.isArray(batchResult) || batchResult.length !== batch.length) {
        throw new AnalysisError('Respons Space IndoBERT tidak cocok dengan jumlah catatan yang dikirim.');
      }
      for (const item of batchResult) {
        if (!item || typeof item !== 'object') {
          throw new AnalysisError('Respons Space IndoBERT memiliki format prediksi yang tidak valid.');
        }
        const prediction = item as Record<string, unknown>;
        if (typeof prediction.label_description !== 'string' || typeof prediction.confidence !== 'number') {
          throw new AnalysisError('Respons Space IndoBERT tidak berisi label dan confidence yang valid.');
        }
        predictions.push({
          label_description: prediction.label_description,
          confidence: prediction.confidence,
        });
      }
      onProgress(Math.min(totalBatches, Math.floor(start / BATCH_SIZE) + 1), totalBatches);
    }
  } finally {
    client.close();
  }
  return predictions;
}
