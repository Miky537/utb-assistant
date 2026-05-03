import { AnimatePresence } from 'motion/react'
import { useAtomValue, useSetAtom } from 'jotai'
import { Bot } from 'lucide-react'
import { isLoadingAtom, messagesAtom, errorAtom, streamingMessageAtom, sendMessageAction } from '@/store/chat-atoms'
import { Avatar, AvatarFallback } from '@/ui/avatar'
import { MessageBubble } from './MessageBubble'
import { TypingIndicator } from './TypingIndicator'
import { useAutoScroll } from './useAutoScroll'
import type { Message } from '@/types/chat'

export function MessageList() {
  const messages = useAtomValue(messagesAtom)
  const streaming = useAtomValue(streamingMessageAtom)
  const isLoading = useAtomValue(isLoadingAtom)
  const error = useAtomValue(errorAtom)
  const sendMessage = useSetAtom(sendMessageAction)

  // Typing indicator stays visible until real LLM tokens fill `content`.
  // Hedge banner arrives earlier (separate field) and does NOT collapse it.
  const showTyping = isLoading && (!streaming || streaming.content.length === 0)

  const scrollRef = useAutoScroll<HTMLDivElement>(
    messages.length + (streaming ? 1 : 0) + (showTyping ? 1 : 0),
  )

  const streamingMessage: Message | null = streaming ? {
    id: streaming.id,
    role: 'assistant',
    content: streaming.content,
    sources: streaming.sources,
    rephrasings: streaming.rephrasings,
    hedge: streaming.hedge,
    createdAt: Date.now(),
  } : null

  const streamingHasContent = !!streamingMessage &&
    (streamingMessage.content.length > 0 || !!streamingMessage.hedge)

  const handleRephrasing = (text: string): void => {
    void sendMessage(text)
  }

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
            <MessageBubble key={m.id} message={m} onRephrasingSelect={handleRephrasing} />
          ))}
        </AnimatePresence>

        {streamingMessage && streamingHasContent && (
          <MessageBubble key={streamingMessage.id} message={streamingMessage} onRephrasingSelect={handleRephrasing} />
        )}

        {showTyping && (
          <div className="flex gap-2.5">
            <Avatar className="h-8 w-8 shrink-0 border border-utb-accent/40">
              <AvatarFallback className="bg-utb-accent/90 text-utb-text text-xs font-semibold">
                <Bot className="h-4 w-4" />
              </AvatarFallback>
            </Avatar>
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
