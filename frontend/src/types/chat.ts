import type { Source } from './api'

export type Role = 'user' | 'assistant'

export interface Message {
  id: string
  role: Role
  content: string
  sources?: Source[]
  createdAt: number
}

export interface SuggestedQuery {
  icon: string
  label: string
  query: string
}
