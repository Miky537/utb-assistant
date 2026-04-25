import { motion } from 'motion/react'
import { Sparkles } from 'lucide-react'

interface RephrasingChipsProps {
  items: string[]
  onSelect: (text: string) => void
}

export function RephrasingChips({ items, onSelect }: RephrasingChipsProps) {
  if (items.length === 0) return null
  return (
    <div className="w-full pt-1">
      <div className="mb-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-muted-foreground">
        <Sparkles className="h-3 w-3" aria-hidden />
        <span>Zkuste se zeptat jinak:</span>
      </div>
      <div className="flex flex-wrap gap-1.5">
        {items.map((text, i) => (
          <motion.button
            key={`${i}-${text}`}
            type="button"
            onClick={() => onSelect(text)}
            className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-utb-accent/40 bg-utb-accent/10 px-3 py-1 text-xs font-medium text-utb-text transition-colors hover:bg-utb-accent/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-utb-primary/40"
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.15 + i * 0.05, duration: 0.2 }}
            whileHover={{ y: -2 }}
            whileTap={{ scale: 0.97 }}
          >
            <span className="truncate text-left">{text}</span>
          </motion.button>
        ))}
      </div>
    </div>
  )
}
