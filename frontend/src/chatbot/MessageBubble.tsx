import { motion } from 'motion/react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Bot, User } from 'lucide-react'
import { Avatar, AvatarFallback } from '@/ui/avatar'
import { SourceChip } from './SourceChip'
import { cn } from '@/lib/cn'
import type { Message } from '@/types/chat'

interface MessageBubbleProps {
  message: Message
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user'

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className={cn('flex w-full gap-2.5', isUser ? 'flex-row-reverse' : 'flex-row')}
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

      <div className={cn('flex max-w-[85%] flex-col gap-2', isUser ? 'items-end' : 'items-start')}>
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
            <div className="prose prose-sm max-w-none [&_a]:text-utb-primary [&_a]:underline [&_code]:rounded [&_code]:bg-background [&_code]:px-1 [&_code]:py-0.5 [&_code]:text-xs [&_p]:my-1 [&_ul]:my-1 [&_ul]:pl-5 [&_strong]:text-utb-primary-dark">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
            </div>
          )}
        </div>

        {!isUser && message.sources && message.sources.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {message.sources.map((source, i) => (
              <SourceChip key={`${message.id}-src-${i}`} source={source} index={i} />
            ))}
          </div>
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
