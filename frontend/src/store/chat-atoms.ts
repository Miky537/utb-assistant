import { atom } from 'jotai'
import { api } from '@/lib/api'
import type { ChatHistoryItem } from '@/types/api'
import type { Message } from '@/types/chat'

export const messagesAtom = atom<Message[]>([])
export const isLoadingAtom = atom<boolean>(false)
export const errorAtom = atom<string | null>(null)

export const isWidgetOpenAtom = atom<boolean>(false)

function generateId(): string {
  return `msg-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function toHistory(messages: Message[]): ChatHistoryItem[] {
  return messages.map((m) => ({ role: m.role, content: m.content }))
}

export const sendMessageAction = atom(null, async (get, set, text: string) => {
  const trimmed = text.trim()
  if (!trimmed) return

  set(errorAtom, null)

  const userMessage: Message = {
    id: generateId(),
    role: 'user',
    content: trimmed,
    createdAt: Date.now(),
  }
  set(messagesAtom, (prev) => [...prev, userMessage])
  set(isLoadingAtom, true)

  try {
    const history = toHistory(get(messagesAtom).slice(0, -1))
    const response = await api.sendMessage({ query: trimmed, history })

    const assistantMessage: Message = {
      id: generateId(),
      role: 'assistant',
      content: response.answer,
      sources: response.sources,
      createdAt: Date.now(),
    }
    set(messagesAtom, (prev) => [...prev, assistantMessage])
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Neznámá chyba při komunikaci s chatbotem.'
    set(errorAtom, message)
  } finally {
    set(isLoadingAtom, false)
  }
})

export const clearChatAction = atom(null, (_get, set) => {
  set(messagesAtom, [])
  set(errorAtom, null)
  set(isLoadingAtom, false)
})
