import { AnimatePresence } from 'motion/react'
import { useAtomValue } from 'jotai'
import { isLoadingAtom, messagesAtom, errorAtom, streamingMessageAtom } from '@/store/chat-atoms'
import { MessageBubble } from './MessageBubble'
import { TypingIndicator } from './TypingIndicator'
import { useAutoScroll } from './useAutoScroll'
import type { Message } from '@/types/chat'

export function MessageList() {
  const messages = useAtomValue(messagesAtom)
  const streaming = useAtomValue(streamingMessageAtom)
  const isLoading = useAtomValue(isLoadingAtom)
  const error = useAtomValue(errorAtom)

  // Render streaming bubble even before first token arrives — typing indicator
  // appears inside it (empty content). Once tokens flow, bubble fills in place.
  const showTyping = isLoading && (!streaming || streaming.content.length === 0)

  const scrollRef = useAutoScroll<HTMLDivElement>(
    messages.length + (streaming ? 1 : 0) + (showTyping ? 1 : 0),
  )

  const streamingMessage: Message | null = streaming ? {
    id: streaming.id,
    role: 'assistant',
    content: streaming.content,
    sources: streaming.sources,
    createdAt: Date.now(),
  } : null

  return (
    <div
      ref={scrollRef}
      className="flex-1 overflow-y-auto scrollbar-thin"
      aria-live="polite"
      aria-busy={isLoading}
    >
      <div className="flex flex-col gap-4 px-4 py-4">
        <AnimatePresence initial={false}>
          {messages.map((m) => (
            <MessageBubble key={m.id} message={m} />
          ))}
        </AnimatePresence>

        {streamingMessage && streamingMessage.content.length > 0 && (
          <MessageBubble key={streamingMessage.id} message={streamingMessage} />
        )}

        {showTyping && (
          <div className="flex gap-2.5">
            <div className="w-8 shrink-0" aria-hidden />
            <TypingIndicator />
          </div>
        )}

        {error && (
          <div className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            Chyba: {error}
          </div>
        )}
      </div>
    </div>
  )
}
