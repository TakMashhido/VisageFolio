import { useEffect, useMemo, useRef, useState } from 'react'
import { day } from './api'

/** Photos per day in the order shown; photos without a date come last under null. */
export type Days = [string | null, number][]

const noon = (d: string) => new Date(`${d}T12:00:00`).getTime() / 1000
const NONE = 'No date'

/** A scroll bar that knows dates. Drag it, or click a year, and the grid goes to the photos of that day. */
export function Rail({ days, at, onGo }: { days: Days; at: number; onGo: (index: number) => void }) {
  const bar = useRef<HTMLDivElement>(null)
  const [drag, setDrag] = useState<number | null>(null)
  const [hover, setHover] = useState<number | null>(null)
  const [moving, setMoving] = useState(false)
  const [tall, setTall] = useState(600)
  const wait = useRef(0)
  const aim = useRef<number | null>(null)

  const { starts, total, years } = useMemo(() => {
    let sum = 0
    const starts: number[] = [], years: { name: string; from: number }[] = []
    for (const [d, c] of days) {
      const name = d ? d.slice(0, 4) : NONE
      if (years.at(-1)?.name !== name) years.push({ name, from: sum })
      starts.push(sum)
      sum += c
    }
    return { starts, total: sum, years }
  }, [days])

  useEffect(() => {
    const size = new ResizeObserver(() => setTall(bar.current?.clientHeight ?? 600))
    size.observe(bar.current!)
    let still = 0
    const free = () => { aim.current = null }
    const roll = () => { setMoving(true); clearTimeout(still); still = window.setTimeout(() => setMoving(false), 1100) }
    addEventListener('scroll', roll, { passive: true })
    addEventListener('wheel', free, { passive: true })
    document.documentElement.classList.add('railed')
    return () => { size.disconnect(); removeEventListener('scroll', roll); removeEventListener('wheel', free); clearTimeout(still); clearTimeout(wait.current); document.documentElement.classList.remove('railed') }
  }, [])

  /** The day that holds the photo at this place in the list. */
  const dayAt = (index: number) => {
    let lo = 0, hi = starts.length - 1
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= index) lo = mid; else hi = mid - 1 }
    return lo
  }
  const said = (index: number) => { const d = days[dayAt(index)]?.[0]; return d ? day(noon(d)) : NONE }
  const last = Math.max(total - 1, 0)
  const from = (y: number) => {
    const r = bar.current!.getBoundingClientRect()
    return Math.round(Math.min(Math.max((y - r.top) / r.height, 0), 1) * last)
  }
  const go = (index: number, soon = false) => {
    clearTimeout(wait.current)
    wait.current = window.setTimeout(() => onGo(index), soon ? 160 : 0)
  }
  // Several days can share a row, so keys count from the day they last went to, until the page is scrolled another way.
  const step = (by: number) => { const d = Math.min(Math.max((aim.current ?? dayAt(at)) + by, 0), days.length - 1); aim.current = d; go(starts[d]) }

  // Names of years need room; the ones that would touch are left out, though dragging still finds them.
  const names: { name: string; from: number; y: number }[] = []
  for (const y of years) {
    const top = (y.from / Math.max(last, 1)) * tall
    if (y.name === NONE && names.length && top - names.at(-1)!.y < 32) names.pop()       // the undated part is worth finding
    if (!names.length || top - names.at(-1)!.y >= 26) names.push({ ...y, y: top })
  }
  const place = drag ?? (aim.current === null ? at : starts[aim.current])
  const spot = drag ?? hover ?? place
  const pct = (i: number) => `${(Math.min(i, last) / Math.max(last, 1)) * 100}%`
  return (
    <div className={`rail${moving || drag !== null || hover !== null ? ' live' : ''}`} ref={bar} role="slider" tabIndex={0} aria-label="Go to a date"
      aria-orientation="vertical" aria-valuemin={0} aria-valuemax={last} aria-valuenow={place} aria-valuetext={said(place)}
      onBlur={() => { aim.current = null }}
      onPointerDown={e => { aim.current = null; if (e.button) return; e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId); const i = from(e.clientY); setDrag(i); go(i, true) }}
      onPointerMove={e => { const i = from(e.clientY); if (drag !== null) { setDrag(i); go(i, true) } else if (e.pointerType === 'mouse') setHover(i) }}
      onPointerUp={e => { if (drag === null) return; go(from(e.clientY)); setDrag(null); setHover(null) }}
      onPointerCancel={() => setDrag(null)} onPointerLeave={() => setHover(null)}
      onKeyDown={e => {
        const by = { ArrowDown: 1, ArrowUp: -1, PageDown: 30, PageUp: -30, Home: -days.length, End: days.length }[e.key]
        if (by) { e.preventDefault(); step(by) }
      }}>
      {names.map(y => <span key={y.name} className={y.name === NONE ? 'year none' : 'year'} style={{ top: pct(y.from) }}>{y.name}</span>)}
      <i className="thumb" style={{ top: pct(place) }} />
      <span className="bubble" style={{ top: pct(spot) }}>{said(spot)}</span>
    </div>
  )
}
