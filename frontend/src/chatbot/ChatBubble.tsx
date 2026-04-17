import { motion } from 'motion/react'
import { MessageCircle } from 'lucide-react'

interface ChatBubbleProps {
  onClick: () => void
}

export function ChatBubble({ onClick }: ChatBubbleProps) {
  return (
    <motion.button
      onClick={onClick}
      initial={{ opacity: 0, scale: 0.6 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.6 }}
      whileHover={{ scale: 1.08 }}
      whileTap={{ scale: 0.95 }}
      transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
      className="group relative flex h-14 w-14 items-center justify-center rounded-full bg-utb-primary text-white shadow-widget focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-utb-primary focus-visible:ring-offset-2"
      aria-label="Otevřít FAI chatbot"
    >
      <motion.span
        className="absolute inset-0 rounded-full bg-utb-primary"
        animate={{ scale: [1, 1.35], opacity: [0.5, 0] }}
        transition={{ duration: 2, repeat: Infinity, ease: 'easeOut' }}
        aria-hidden
      />
      <motion.span
        className="absolute -top-1 -right-1 h-3.5 w-3.5 rounded-full bg-utb-accent ring-2 ring-white"
        animate={{ scale: [1, 1.15, 1] }}
        transition={{ duration: 1.6, repeat: Infinity }}
        aria-hidden
      />
      <MessageCircle className="relative h-6 w-6" strokeWidth={2.2} />
    </motion.button>
  )
}
