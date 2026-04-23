import { useEffect, useRef } from 'react'
import { motion } from 'motion/react'
import { useAtomValue, useSetAtom } from 'jotai'
import { X, Bot, RotateCcw } from 'lucide-react'
import { Button } from '@/ui/button'
import {
  messagesAtom,
  isLoadingAtom,
  sendMessageAction,
  clearChatAction,
} from '@/store/chat-atoms'
import { MessageList } from './MessageList'
import { ChatInput, type ChatInputHandle } from './ChatInput'
import { WelcomeScreen } from './WelcomeScreen'

interface ChatPanelProps {
  onClose: () => void
}

export function ChatPanel({ onClose }: ChatPanelProps) {
  const messages = useAtomValue(messagesAtom)
  const isLoading = useAtomValue(isLoadingAtom)
  const sendMessage = useSetAtom(sendMessageAction)
  const clearChat = useSetAtom(clearChatAction)

  const inputRef = useRef<ChatInputHandle>(null)

  useEffect(() => {
    const onEsc = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onEsc)
    return () => window.removeEventListener('keydown', onEsc)
  }, [onClose])

  useEffect(() => {
    const t = setTimeout(() => inputRef.current?.focus(), 200)
    return () => clearTimeout(t)
  }, [])

  // After the assistant finishes streaming, return focus to the input so the
  // user can type the next question without re-clicking. We watch the
  // isLoading transition from true → false; the initial false state on mount
  // is ignored because the previous-value ref starts at false.
  const wasLoadingRef = useRef(isLoading)
  useEffect(() => {
    if (wasLoadingRef.current && !isLoading) {
      // Delay one tick so the textarea is no longer disabled (focus on a
      // disabled element is dropped silently in some browsers).
      const t = setTimeout(() => inputRef.current?.focus(), 50)
      return () => clearTimeout(t)
    }
    wasLoadingRef.current = isLoading
  }, [isLoading])

  const handleSend = (text: string): void => {
    void sendMessage(text)
  }

  const handlePickSuggestion = (query: string): void => {
    void sendMessage(query)
  }

  const hasMessages = messages.length > 0

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.88, y: 12 }}
      animate={{ opacity: 1, scale: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.88, y: 12 }}
      transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
      style={{ transformOrigin: 'bottom right' }}
      className="fixed inset-0 flex flex-col overflow-hidden bg-card shadow-widget sm:static sm:h-[min(620px,calc(100dvh-3rem))] sm:w-[400px] sm:rounded-2xl sm:border sm:border-border"
      role="dialog"
      aria-label="FAI chatbot"
    >
      <header className="flex items-center gap-3 border-b border-border bg-utb-primary px-4 py-3 text-white">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-white/15">
          <Bot className="h-5 w-5" />
        </div>
        <div className="flex-1 min-w-0">
          <h3 className="text-sm font-semibold leading-tight">FAI Asistent</h3>
          <p className="text-[11px] text-white/70">Online — obvykle odpoví okamžitě</p>
        </div>
        {hasMessages && (
          <Button
            variant="ghost"
            size="icon"
            onClick={clearChat}
            className="h-8 w-8 text-white/80 hover:bg-white/10 hover:text-white"
            aria-label="Vyčistit chat"
            title="Nová konverzace"
          >
            <RotateCcw className="h-4 w-4" />
          </Button>
        )}
        <Button
          variant="ghost"
          size="icon"
          onClick={onClose}
          className="h-8 w-8 text-white/80 hover:bg-white/10 hover:text-white"
          aria-label="Zavřít chat"
        >
          <X className="h-4 w-4" />
        </Button>
      </header>

      <div className="flex min-h-0 flex-1 flex-col">
        {hasMessages ? <MessageList /> : <WelcomeScreen onPick={handlePickSuggestion} />}
      </div>

      <ChatInput
        ref={inputRef}
        onSend={handleSend}
        disabled={isLoading}
        placeholder={hasMessages ? 'Pokračujte v konverzaci…' : 'Napište svůj dotaz…'}
      />

      <div className="border-t border-border bg-muted/50 px-3 py-1.5 text-center text-[10px] text-muted-foreground">
        Demo verze • Odpovědi generuje AI a mohou obsahovat nepřesnosti
      </div>
    </motion.div>
  )
}
