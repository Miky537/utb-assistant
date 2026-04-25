import type { ChatApi, ChatRequest, StreamChunk } from '@/types/api'
import { matchDemoResponse } from './demo-responses'

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// Mock streaming: emit canned answer in 2-8 char chunks every 25-60 ms.
// Char-level (not word-level) so markdown tokens like `**bold**` aren't broken mid-emit
// across renders (would cause ReactMarkdown re-parse jitter).
class MockChatApi implements ChatApi {
  async *sendMessage(req: ChatRequest, signal?: AbortSignal): AsyncIterable<StreamChunk> {
    const match = matchDemoResponse(req.query)
    // Initial mock latency to mimic search.
    await delay(400)
    if (signal?.aborted) return

    const text = match.answer
    let i = 0
    let firstToken = true
    while (i < text.length) {
      if (signal?.aborted) return
      const chunkSize = 2 + Math.floor(Math.random() * 7) // 2..8
      const slice = text.slice(i, i + chunkSize)
      i += chunkSize
      yield { type: 'token', text: slice }
      if (firstToken) {
        yield { type: 'sources', sources: match.sources }
        firstToken = false
      }
      await delay(25 + Math.floor(Math.random() * 36)) // 25..60 ms
    }
    if (firstToken) {
      // Empty answer edge case — still emit sources so UI shows them.
      yield { type: 'sources', sources: match.sources }
    }
    if (match.rephrasings && match.rephrasings.length > 0) {
      yield { type: 'rephrasings', items: match.rephrasings }
    }
    yield { type: 'done' }
  }
}

function mapHttpError(status: number): string {
  return (
    status === 422 ? 'Neplatný dotaz.' :
    status === 429 ? 'Příliš mnoho dotazů, zkuste to za chvíli.' :
    status === 504 ? 'Chatbot neodpovídá, zkuste to znovu.' :
    status >= 500  ? 'Služba dočasně nedostupná.' :
                     'Něco se pokazilo.'
  )
}

class HttpChatApi implements ChatApi {
  constructor(private readonly endpoint: string = '/chat') {}

  async *sendMessage(req: ChatRequest, signal?: AbortSignal): AsyncIterable<StreamChunk> {
    let resp: Response
    try {
      resp = await fetch(this.endpoint, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(req),
        signal,
      })
    } catch (e) {
      if ((e as DOMException)?.name === 'AbortError') return
      yield { type: 'error', message: 'Nelze se připojit k serveru.' }
      return
    }

    if (!resp.ok) {
      yield { type: 'error', message: mapHttpError(resp.status) }
      return
    }

    if (!resp.body) {
      yield { type: 'error', message: 'Server nevrátil tělo odpovědi.' }
      return
    }

    const reader = resp.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        // NDJSON: split on newline, last fragment may be incomplete (keep in buffer).
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''
        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed) continue
          try {
            yield JSON.parse(trimmed) as StreamChunk
          } catch (e) {
            console.error('NDJSON parse failed for line:', JSON.stringify(trimmed.slice(0, 200)), 'error:', e)
            // Skip malformed line, keep going.
          }
        }
      }
      // Flush trailing buffer (final line without newline).
      const final = buffer.trim()
      if (final) {
        try {
          yield JSON.parse(final) as StreamChunk
        } catch (e) {
          console.error('NDJSON final flush parse failed:', JSON.stringify(final.slice(0, 200)), 'error:', e)
        }
      }
    } catch (e) {
      if ((e as DOMException)?.name !== 'AbortError') {
        console.error('NDJSON stream read failed:', e)
        yield { type: 'error', message: 'Spojení přerušeno.' }
      }
    } finally {
      try { reader.releaseLock() } catch { /* noop */ }
    }
  }
}

const useMock = import.meta.env.VITE_USE_MOCK !== 'false'
export const api: ChatApi = useMock ? new MockChatApi() : new HttpChatApi()

export type { ChatApi, ChatRequest, StreamChunk } from '@/types/api'
