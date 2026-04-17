import { motion } from 'motion/react'
import { ExternalLink } from 'lucide-react'
import type { Source } from '@/types/api'

interface SourceChipProps {
  source: Source
  index: number
}

export function SourceChip({ source, index }: SourceChipProps) {
  return (
    <motion.a
      href={source.url}
      target="_blank"
      rel="noopener noreferrer"
      className="inline-flex items-center gap-1.5 rounded-full border border-utb-primary/20 bg-utb-primary/5 px-3 py-1 text-xs font-medium text-utb-primary transition-colors hover:bg-utb-primary/10"
      initial={{ opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.15 + index * 0.05, duration: 0.25 }}
      whileHover={{ y: -2 }}
    >
      <ExternalLink className="h-3 w-3" />
      <span className="max-w-[220px] truncate">{source.title}</span>
    </motion.a>
  )
}
