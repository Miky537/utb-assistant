import { motion } from 'motion/react'
import { Sparkles, GraduationCap, Calendar, Mail, Globe } from 'lucide-react'
import { Button } from '@/ui/button'
import type { SuggestedQuery } from '@/types/chat'

const SUGGESTIONS: SuggestedQuery[] = [
  { icon: 'grad', label: 'Podmínky přijetí', query: 'Jaké jsou podmínky přijetí na FAI?' },
  { icon: 'cal', label: 'Harmonogram semestru', query: 'Kdy začíná zimní semestr?' },
  { icon: 'mail', label: 'Studijní oddělení', query: 'Kde najdu kancelář studijního oddělení FAI?' },
  { icon: 'globe', label: 'Erasmus+', query: 'Jak funguje Erasmus na FAI?' },
]

const ICONS = {
  grad: GraduationCap,
  cal: Calendar,
  mail: Mail,
  globe: Globe,
} as const

interface WelcomeScreenProps {
  onPick: (query: string) => void
}

export function WelcomeScreen({ onPick }: WelcomeScreenProps) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-6 px-6 py-8 text-center">
      <motion.div
        initial={{ scale: 0.8, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ duration: 0.4, ease: 'easeOut' }}
        className="relative"
      >
        <div className="absolute inset-0 -z-10 rounded-full bg-utb-primary/20 blur-2xl" />
        <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-utb-primary text-white shadow-lg">
          <Sparkles className="h-8 w-8" />
        </div>
      </motion.div>

      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="space-y-1.5"
      >
        <h2 className="text-lg font-semibold">Dobrý den, jsem FAI asistent</h2>
        <p className="text-sm text-muted-foreground">
          Pomohu vám s dotazy o studiu na Fakultě aplikované informatiky UTB.
        </p>
      </motion.div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.2 }}
        className="grid w-full auto-rows-fr grid-cols-2 gap-2"
      >
        {SUGGESTIONS.map((s, i) => {
          const Icon = ICONS[s.icon as keyof typeof ICONS]
          return (
            <motion.div
              key={s.query}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.25 + i * 0.05 }}
              className="h-full"
            >
              <Button
                variant="outline"
                onClick={() => onPick(s.query)}
                className="h-full min-h-10 w-full justify-start gap-2 whitespace-normal py-2.5 text-left leading-snug"
              >
                <Icon className="h-4 w-4 shrink-0 text-utb-primary" />
                <span className="text-xs font-medium break-words">{s.label}</span>
              </Button>
            </motion.div>
          )
        })}
      </motion.div>
    </div>
  )
}
