import { useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Bot, Check, ChevronDown, Copy, User } from 'lucide-react'
import { Avatar, AvatarFallback } from '@/ui/avatar'
import { SourceChip } from './SourceChip'
import { RephrasingChips } from './RephrasingChips'
import { cn } from '@/lib/cn'
import type { Message } from '@/types/chat'

interface MessageBubbleProps {
  message: Message
  onRephrasingSelect?: (text: string) => void
}

export function MessageBubble({ message, onRephrasingSelect }: MessageBubbleProps) {
  const isUser = message.role === 'user'
  const [sourcesOpen, setSourcesOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const hasSources = !isUser && !!message.sources && message.sources.length > 0
  const hasRephrasings = !isUser && !!message.rephrasings && message.rephrasings.length > 0
  const canCopy = !isUser && message.content.length > 0

  const handleCopy = async () => {
    const text = message.content
    let ok = false
    try {
      if (window.isSecureContext && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text)
        ok = true
      } else {
        // Insecure context (HTTP) fallback: legacy textarea + execCommand.
        const ta = document.createElement('textarea')
        ta.value = text
        ta.setAttribute('readonly', '')
        ta.style.position = 'fixed'
        ta.style.top = '0'
        ta.style.left = '0'
        ta.style.opacity = '0'
        document.body.appendChild(ta)
        ta.focus()
        ta.select()
        ok = document.execCommand('copy')
        document.body.removeChild(ta)
      }
    } catch {
      ok = false
    }
    if (ok) {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    }
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className={cn('group flex w-full gap-2.5', isUser ? 'flex-row-reverse' : 'flex-row')}
    >
      <Avatar
        className={cn(
          'h-8 w-8 shrink-0 border',
          isUser ? 'border-utb-primary/30' : 'border-utb-accent/40',
        )}
      >
        <AvatarFallback
          className={cn(
            'text-xs font-semibold',
            isUser ? 'bg-utb-primary text-white' : 'bg-utb-accent/90 text-utb-text',
          )}
        >
          {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
        </AvatarFallback>
      </Avatar>

      <div className={cn('flex max-w-[85%] flex-col gap-1.5', isUser ? 'items-end' : 'items-start')}>
        {!isUser && message.hedge && (
          <div
            className="rounded-2xl rounded-bl-sm border-l-2 border-utb-accent bg-utb-accent/15 px-4 py-2 text-xs italic text-muted-foreground shadow-sm whitespace-pre-wrap"
            role="note"
          >
            {message.hedge.trim()}
          </div>
        )}
        {(isUser || message.content.length > 0) && (
          <div
            className={cn(
              'rounded-2xl px-4 py-2.5 text-sm leading-relaxed shadow-sm',
              isUser
                ? 'rounded-br-sm bg-utb-primary text-white'
                : 'rounded-bl-sm bg-muted text-foreground',
            )}
          >
            {isUser ? (
              <p className="whitespace-pre-wrap">{message.content}</p>
            ) : (
              <div className="prose prose-sm max-w-none [&_a]:text-utb-primary [&_a]:underline [&_code]:rounded [&_code]:bg-background [&_code]:px-1 [&_code]:py-0.5 [&_code]:text-xs [&_p]:my-1 [&_ul]:my-1 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-1 [&_ol]:list-decimal [&_ol]:pl-5 [&_li]:my-0.5 [&_strong]:text-utb-primary-dark">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
              </div>
            )}
          </div>
        )}

        {(canCopy || hasSources) && (
          <div className="flex w-full items-center gap-2">
            {hasSources && (
              <button
                type="button"
                onClick={() => setSourcesOpen((o) => !o)}
                aria-expanded={sourcesOpen}
                aria-controls={`${message.id}-sources`}
                className="group inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium text-muted-foreground transition-colors hover:text-utb-primary focus-visible:text-utb-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-utb-primary/40"
              >
                <ChevronDown
                  className={cn(
                    'h-3 w-3 transition-transform duration-200',
                    sourcesOpen && 'rotate-180',
                  )}
                  aria-hidden
                />
                <span className="underline-offset-2 group-hover:underline">
                  Z čeho jsem čerpal?
                </span>
                <span className="text-muted-foreground/60 group-hover:text-utb-primary/60">
                  ({message.sources!.length})
                </span>
              </button>
            )}
            {canCopy && (
              <button
                type="button"
                onClick={handleCopy}
                aria-label={copied ? 'Zkopírováno' : 'Kopírovat odpověď'}
                title={copied ? 'Zkopírováno' : 'Kopírovat odpověď'}
                className="ml-auto rounded-md p-1 text-muted-foreground/70 opacity-0 transition-opacity hover:text-utb-primary focus-visible:opacity-100 focus-visible:text-utb-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-utb-primary/40 group-hover:opacity-100 [@media(hover:none)]:opacity-60"
              >
                {copied ? <Check className="h-3.5 w-3.5" aria-hidden /> : <Copy className="h-3.5 w-3.5" aria-hidden />}
              </button>
            )}
          </div>
        )}

        {hasSources && (
          <AnimatePresence initial={false}>
            {sourcesOpen && (
              <motion.div
                key="sources"
                id={`${message.id}-sources`}
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
                className="w-full overflow-hidden"
              >
                <div className="flex flex-wrap gap-1.5 pt-2">
                  {message.sources!.map((source, i) => (
                    <SourceChip key={`${message.id}-src-${i}`} source={source} index={i} />
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        )}

        {hasRephrasings && onRephrasingSelect && (
          <RephrasingChips
            items={message.rephrasings!}
            onSelect={onRephrasingSelect}
          />
        )}

        {!isUser && message.streamError && (
          <div className="text-xs text-destructive/80">
            ⚠ Odpověď přerušena: {message.streamError}
          </div>
        )}
      </div>
    </motion.div>
  )
}
