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

export interface ChatApi {
  sendMessage(req: ChatRequest): Promise<ChatResponse>
}
