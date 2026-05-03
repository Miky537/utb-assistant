export interface Source {
  title: string
  url: string
  score?: number
}

export interface ChatHistoryItem {
  role: 'user' | 'assistant'
  content: string
}

export interface ChatRequest {
  query: string
  history: ChatHistoryItem[]
}

export interface ChatResponse {
  answer: string
  sources: Source[]
}

// Streaming events from /chat NDJSON. Backend sends one JSON object per line.
// 'hedge' = pre-LLM banner (PARTIAL/ABSTAIN/TIME_AWARE); arrives before any
// 'token' and must NOT collapse the typing indicator.
export type StreamChunk =
  | { type: 'token'; text: string }
  | { type: 'hedge'; text: string }
  | { type: 'sources'; sources: Source[] }
  | { type: 'rephrasings'; items: string[] }
  | { type: 'done' }
  | { type: 'error'; message: string }

export interface ChatApi {
  // Returns an async iterable of chunks. Caller appends tokens to UI in real time.
  // AbortSignal cancels both the network read and (best-effort) the backend stream.
  sendMessage(req: ChatRequest, signal?: AbortSignal): AsyncIterable<StreamChunk>
}
