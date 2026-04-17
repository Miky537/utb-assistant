import type { ChatApi, ChatRequest, ChatResponse } from '@/types/api'
import { matchDemoResponse } from './demo-responses'

function randomDelay(min: number, max: number): Promise<void> {
  const delay = Math.floor(Math.random() * (max - min + 1)) + min
  return new Promise((resolve) => setTimeout(resolve, delay))
}

class MockChatApi implements ChatApi {
  async sendMessage(req: ChatRequest): Promise<ChatResponse> {
    await randomDelay(800, 1500)
    const match = matchDemoResponse(req.query)
    return {
      answer: match.answer,
      sources: match.sources,
    }
  }
}

function mapHttpError(status: number): Error {
  const msg =
    status === 422 ? 'Neplatný dotaz.' :
    status === 429 ? 'Příliš mnoho dotazů, zkuste to za chvíli.' :
    status === 504 ? 'Chatbot neodpovídá, zkuste to znovu.' :
    status >= 500  ? 'Služba dočasně nedostupná.' :
                     'Něco se pokazilo.'
  return new Error(msg)
}

class HttpChatApi implements ChatApi {
  constructor(private readonly endpoint: string = '/chat') {}

  async sendMessage(req: ChatRequest): Promise<ChatResponse> {
    let resp: Response
    try {
      resp = await fetch(this.endpoint, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(req),
        signal: AbortSignal.timeout(80_000),
      })
    } catch {
      throw new Error('Nelze se připojit k serveru.')
    }
    if (!resp.ok) throw mapHttpError(resp.status)
    return (await resp.json()) as ChatResponse
  }
}

const useMock = import.meta.env.VITE_USE_MOCK !== 'false'
export const api: ChatApi = useMock ? new MockChatApi() : new HttpChatApi()

export type { ChatApi, ChatRequest, ChatResponse }
