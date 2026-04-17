import { AnimatePresence } from 'motion/react'
import { useAtom } from 'jotai'
import { isWidgetOpenAtom } from '@/store/chat-atoms'
import { ChatBubble } from './ChatBubble'
import { ChatPanel } from './ChatPanel'

export function ChatWidget() {
  const [isOpen, setIsOpen] = useAtom(isWidgetOpenAtom)

  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-50 sm:bottom-6 sm:right-6">
      <div className="pointer-events-auto">
        <AnimatePresence mode="wait" initial={false}>
          {isOpen ? (
            <ChatPanel key="panel" onClose={() => setIsOpen(false)} />
          ) : (
            <ChatBubble key="bubble" onClick={() => setIsOpen(true)} />
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
