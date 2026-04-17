import {
  forwardRef,
  useImperativeHandle,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react'
import { Send } from 'lucide-react'
import { Button } from '@/ui/button'
import { Textarea } from '@/ui/textarea'

export interface ChatInputHandle {
  focus: () => void
  setValue: (value: string) => void
}

interface ChatInputProps {
  onSend: (text: string) => void
  disabled: boolean
  placeholder?: string
}

export const ChatInput = forwardRef<ChatInputHandle, ChatInputProps>(
  ({ onSend, disabled, placeholder = 'Napište dotaz…' }, ref) => {
    const [value, setValue] = useState('')
    const textareaRef = useRef<HTMLTextAreaElement>(null)

    useImperativeHandle(ref, () => ({
      focus: () => textareaRef.current?.focus(),
      setValue: (v: string) => setValue(v),
    }))

    const submit = (): void => {
      const trimmed = value.trim()
      if (!trimmed || disabled) return
      onSend(trimmed)
      setValue('')
    }

    const handleSubmit = (e: FormEvent<HTMLFormElement>): void => {
      e.preventDefault()
      submit()
    }

    const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>): void => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        submit()
      }
    }

    return (
      <form
        onSubmit={handleSubmit}
        className="flex items-end gap-2 border-t border-border bg-card px-3 py-3"
      >
        <Textarea
          ref={textareaRef}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          rows={1}
          maxLength={800}
          disabled={disabled}
          className="min-h-[40px] max-h-[120px] flex-1 py-2 text-sm scrollbar-thin"
          aria-label="Vstup pro dotaz"
        />
        <Button
          type="submit"
          size="icon"
          disabled={disabled || !value.trim()}
          className="h-10 w-10 shrink-0"
          aria-label="Odeslat dotaz"
        >
          <Send className="h-4 w-4" />
        </Button>
      </form>
    )
  },
)
ChatInput.displayName = 'ChatInput'
