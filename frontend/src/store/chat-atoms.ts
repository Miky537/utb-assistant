import { atom } from 'jotai'
import { api } from '@/lib/api'
import type { ChatHistoryItem, Source } from '@/types/api'
import type { Message } from '@/types/chat'

// Committed messages — settled, no further updates after push.
export const messagesAtom = atom<Message[]>([])

// Volatile streaming bubble. While non-null, MessageList renders it as the last
// assistant turn. On stream end we move it into messagesAtom and reset to null.
// Split from messagesAtom so that per-token updates don't re-render every other bubble.
export interface StreamingMessage {
  id: string
  content: string
  sources: Source[]
  rephrasings?: string[]
  // Pre-LLM banner; kept separate from `content` so the typing indicator
  // (gated on `content.length === 0`) stays visible until real tokens arrive.
  hedge?: string
  streamError?: string
}
export const streamingMessageAtom = atom<StreamingMessage | null>(null)

export const isLoadingAtom = atom<boolean>(false)
export const errorAtom = atom<string | null>(null)

export const isWidgetOpenAtom = atom<boolean>(false)

function generateId(): string {
  return `msg-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

// Clamp history to the backend ChatRequest validators (schemas.py):
//   - HistoryItem.content: min_length=1   → drop empty messages
//   - ChatRequest.history: max_length=6   → keep newest 3 user/assistant pairs (matches rag_chatbot.MAX_HISTORY)
//   - HistoryItem.content: max_length=2000 → truncate long markdown answers
// Silent normalization — the atom state keeps full fidelity; only the wire is clamped.
const HISTORY_MAX_ITEMS = 6
const HISTORY_CONTENT_MAX_CHARS = 2000

function toHistory(messages: Message[]): ChatHistoryItem[] {
  // Walk the timeline as user→assistant pairs and keep only complete, non-empty pairs.
  // Filtering individual messages would break user→assistant alternation when an
  // assistant turn has empty content (stream error / network drop), and the backend
  // adapter would 422 every subsequent request.
  const paired: Message[] = []
  for (let i = 0; i + 1 < messages.length; i += 2) {
    const u = messages[i]
    const a = messages[i + 1]
    if (u.role !== 'user' || a.role !== 'assistant') continue
    if (!u.content.trim() || !a.content.trim()) continue
    paired.push(u, a)
  }
  return paired
    .slice(-HISTORY_MAX_ITEMS)
    .map((m) => ({
      role: m.role,
      content: m.content.length > HISTORY_CONTENT_MAX_CHARS
        ? m.content.slice(0, HISTORY_CONTENT_MAX_CHARS)
        : m.content,
    }))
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

  // Initialise the streaming bubble. Empty content + empty sources; tokens append below.
  const streamId = generateId()
  set(streamingMessageAtom, { id: streamId, content: '', sources: [] })

  let streamError: string | undefined
  try {
    const history = toHistory(get(messagesAtom).slice(0, -1))
    for await (const chunk of api.sendMessage({ query: trimmed, history })) {
      if (chunk.type === 'token') {
        set(streamingMessageAtom, (curr) => curr && {
          ...curr,
          content: curr.content + chunk.text,
        })
      } else if (chunk.type === 'hedge') {
        set(streamingMessageAtom, (curr) => curr && { ...curr, hedge: chunk.text })
      } else if (chunk.type === 'sources') {
        set(streamingMessageAtom, (curr) => curr && {
          ...curr,
          sources: chunk.sources,
        })
      } else if (chunk.type === 'rephrasings') {
        set(streamingMessageAtom, (curr) => curr && {
          ...curr,
          rephrasings: chunk.items,
        })
      } else if (chunk.type === 'error') {
        streamError = chunk.message
        // Don't break — backend may still send 'done' after error event.
      } else if (chunk.type === 'done') {
        break
      }
    }
  } catch (err) {
    streamError = err instanceof Error ? err.message : 'Neznámá chyba při komunikaci s chatbotem.'
  } finally {
    // Commit streaming bubble into messagesAtom (always, even with partial text + error).
    const streaming = get(streamingMessageAtom)
    if (streaming) {
      const assistantMessage: Message = {
        id: streaming.id,
        role: 'assistant',
        content: streaming.content,
        sources: streaming.sources,
        rephrasings: streaming.rephrasings,
        hedge: streaming.hedge,
        createdAt: Date.now(),
        streamError,
      }
      set(messagesAtom, (prev) => [...prev, assistantMessage])
      set(streamingMessageAtom, null)
    }
    if (streamError) set(errorAtom, streamError)
    set(isLoadingAtom, false)
  }
})

export const clearChatAction = atom(null, (_get, set) => {
  set(messagesAtom, [])
  set(streamingMessageAtom, null)
  set(errorAtom, null)
  set(isLoadingAtom, false)
})
