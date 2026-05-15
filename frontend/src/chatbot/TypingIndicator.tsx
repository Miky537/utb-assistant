import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'

const STAGES = ['Přemýšlím', 'Hledám ve zdrojích', 'Skládám odpověď'] as const

export function TypingIndicator() {
  const [stage, setStage] = useState(0)

  useEffect(() => {
    const id = setInterval(() => {
      setStage((s) => (s + 1) % STAGES.length)
    }, 2800)
    return () => clearInterval(id)
  }, [])

  return (
    <div
      className="flex items-center gap-2 rounded-2xl bg-muted px-4 py-3"
      aria-label="Chatbot pracuje"
    >
      <div className="flex items-center gap-1.5">
        {[0, 1, 2].map((i) => (
          <motion.span
            key={i}
            className="inline-block h-2 w-2 rounded-full bg-utb-primary"
            animate={{ opacity: [0.3, 1, 0.3], y: [0, -3, 0] }}
            transition={{ duration: 1.2, repeat: Infinity, delay: i * 0.18, ease: 'easeInOut' }}
          />
        ))}
      </div>
      <div className="relative h-4 overflow-hidden text-xs text-muted-foreground">
        <AnimatePresence mode="wait">
          <motion.span
            key={stage}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
            className="block whitespace-nowrap"
          >
            {STAGES[stage]}…
          </motion.span>
        </AnimatePresence>
      </div>
    </div>
  )
}
