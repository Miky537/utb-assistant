import type { Source } from './api'

export type Role = 'user' | 'assistant'

export interface Message {
  id: string
  role: Role
  content: string
  sources?: Source[]
  // LLM-suggested alternative phrasings emitted on the ABSTAIN_SOFT path.
  rephrasings?: string[]
  // Pre-LLM banner (PARTIAL / ABSTAIN_SOFT / TIME_AWARE), rendered above content.
  hedge?: string
  createdAt: number
  // Set when stream was interrupted mid-answer (network drop, backend timeout, etc.).
  // UI shows a "(přerušeno)" badge but keeps the partial text.
  streamError?: string
}

export interface SuggestedQuery {
  icon: string
  label: string
  query: string
}
