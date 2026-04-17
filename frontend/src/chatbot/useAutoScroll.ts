import { useEffect, useRef, type RefObject } from 'react'

export function useAutoScroll<T extends HTMLElement>(
  dependency: unknown,
): RefObject<T | null> {
  const ref = useRef<T>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [dependency])

  return ref
}
