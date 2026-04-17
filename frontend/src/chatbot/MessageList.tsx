import { AnimatePresence } from 'motion/react'
import { useAtomValue } from 'jotai'
import { isLoadingAtom, messagesAtom, errorAtom } from '@/store/chat-atoms'
import { MessageBubble } from './MessageBubble'
import { TypingIndicator } from './TypingIndicator'
import { useAutoScroll } from './useAutoScroll'

export function MessageList() {
  const messages = useAtomValue(messagesAtom)
  const isLoading = useAtomValue(isLoadingAtom)
  const error = useAtomValue(errorAtom)

  const scrollRef = useAutoScroll<HTMLDivElement>(messages.length + (isLoading ? 1 : 0))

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

        {isLoading && (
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
