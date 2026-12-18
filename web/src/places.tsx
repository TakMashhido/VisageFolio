import { useEffect, useMemo, useRef, useState } from 'react'
import { day, get, n, plural, post, thumb, type Facets, type Job, type PhotoDetail, type Place, type Town, type Trip } from './api'
import { Dialog, Empty, useAction, useApp, useData } from './components'
import { Mosaics } from './explore'
import { Working } from './system'
import { HideAll } from './vault'

// --- the map --------------------------------------------------------------------------------------

/** Positions on a square world from 0 to 1, stretched towards the poles as web maps are. */
const across = (lon: number) => (lon + 180) / 360
const down = (lat: number) => 0.5 - Math.log(Math.tan(Math.PI / 4 + (Math.max(-84, Math.min(84, lat)) * Math.PI) / 360)) / (2 * Math.PI)
const UNIT = 1000

/** The coast of the world comes with the app, so looking at the map never tells anyone where you have been. */
let coast: Promise<string> | null = null
const loadCoast = () => coast ??= fetch('/land.json').then(r => r.json()).then((d: { unit: number; rings: number[][] }) => d.rings.map(r => {
  let x = r[0], y = r[1], out = ''
  for (let i = 2; i <= r.length; i += 2) {
    out += `${out ? 'L' : 'M'}${(across(x / d.unit) * UNIT).toFixed(3)} ${(down(y / d.unit) * UNIT).toFixed(3)}`
    x += r[i]; y += r[i + 1]
  }
  return out + 'Z'
}).join(''))

interface View { x: number; y: number; w: number }           // the middle of the map, and how many pixels wide the whole world is
const MOST = 256 * 2 ** 12
const PIN = 74
const NAME = 104                            // a pin with its name is wider than it is tall

function WorldMap({ places }: { places: Place[] }) {
  const { go } = useApp()
  const box = useRef<HTMLDivElement>(null)
  const [land, setLand] = useState('')
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [view, setView] = useState<View | null>(null)
  const fingers = useRef(new Map<number, { x: number; y: number }>())
  const moved = useRef(0)
  const spots = useMemo(() => places.map(p => ({ ...p, x: across(p.lon), y: down(p.lat) })), [places])

  useEffect(() => { let live = true; loadCoast().then(d => live && setLand(d), () => { coast = null }); return () => { live = false } }, [])
  useEffect(() => {
    const el = box.current!
    const watch = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    watch.observe(el)
    return () => watch.disconnect()
  }, [])

  const fit = (some: { x: number; y: number }[]): View => {
    const xs = some.map(s => s.x), ys = some.map(s => s.y)
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const w = Math.min((size.w - 2 * PIN) / Math.max(x1 - x0, 1e-9), (size.h - 2.4 * PIN) / Math.max(y1 - y0, 1e-9), 256 * 2 ** 9)
    return tame({ x: (x0 + x1) / 2, y: (y0 + y1) / 2, w })
  }
  const tame = (v: View): View => {
    const w = Math.min(Math.max(v.w, size.w, size.h), MOST), half = size.h / w / 2
    return { w, x: Math.min(Math.max(v.x, 0), 1), y: Math.min(Math.max(v.y, half), 1 - half) }
  }
  // Open on where nearly all photos were taken; one stray picture must not shrink the map to the whole world.
  const main = useMemo(() => {
    const all = spots.reduce((s, p) => s + p.count, 0)
    let sum = 0
    return spots.filter(p => { const more = sum < all * 0.97; sum += p.count; return more })
  }, [spots])
  const at = view ?? (size.w && main.length ? fit(main) : null)

  const zoom = (by: number, px = size.w / 2, py = size.h / 2) => setView(() => {
    if (!at) return null
    const w = Math.min(Math.max(at.w * by, size.w), MOST)
    const dx = px - size.w / 2, dy = py - size.h / 2
    return tame({ w, x: at.x + dx / at.w - dx / w, y: at.y + dy / at.w - dy / w })       // what is under the pointer stays there
  })
  const pan = (dx: number, dy: number) => at && setView(tame({ ...at, x: at.x - dx / at.w, y: at.y - dy / at.w }))
  const wheel = useRef(zoom)
  wheel.current = zoom
  useEffect(() => {
    const el = box.current!
    const turn = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey && !el.contains(document.activeElement)) return      // scrolling the page past the map must not zoom it
      e.preventDefault()
      const r = el.getBoundingClientRect()
      wheel.current(Math.exp(-e.deltaY * 0.0022), e.clientX - r.left, e.clientY - r.top)
    }
    el.addEventListener('wheel', turn, { passive: false })
    return () => el.removeEventListener('wheel', turn)
  }, [])

  // Towns whose pins would overlap share one, named after the town with most photos.
  const pins = useMemo(() => {
    if (!at) return []
    const out: { x: number; y: number; count: number; towns: typeof spots }[] = []
    for (const s of spots) {
      const x = (s.x - at.x) * at.w + size.w / 2, y = (s.y - at.y) * at.w + size.h / 2
      const near = out.find(p => Math.abs(p.x - x) < NAME && Math.abs(p.y - y) < PIN)
      if (near) { near.count += s.count; near.towns.push(s) } else out.push({ x, y, count: s.count, towns: [s] })
    }
    return out.filter(p => p.x > -PIN && p.y > -PIN && p.x < size.w + PIN && p.y < size.h + PIN)
  }, [at, spots, size])

  const drop = (e: React.PointerEvent) => { fingers.current.delete(e.pointerId) }
  return (
    <div className="map" ref={box} tabIndex={0} role="group" aria-label="Map of your photos. Arrow keys move it, plus and minus zoom."
      onKeyDown={e => {
        const step = { ArrowLeft: [90, 0], ArrowRight: [-90, 0], ArrowUp: [0, 90], ArrowDown: [0, -90] }[e.key]
        if (step && e.target === box.current) { e.preventDefault(); pan(step[0], step[1]) }
        if (e.key === '+' || e.key === '=') zoom(1.7)
        if (e.key === '-') zoom(1 / 1.7)
      }}
      onPointerDown={e => { fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY }); if (fingers.current.size === 1) moved.current = 0 }}
      onPointerMove={e => {
        const old = fingers.current.get(e.pointerId)
        if (!old) return
        const others = [...fingers.current].filter(([k]) => k !== e.pointerId).map(([, v]) => v)
        fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
        if (others.length) {
          const r = box.current!.getBoundingClientRect(), o = others[0]
          zoom(Math.hypot(e.clientX - o.x, e.clientY - o.y) / Math.max(Math.hypot(old.x - o.x, old.y - o.y), 1), (e.clientX + o.x) / 2 - r.left, (e.clientY + o.y) / 2 - r.top)
          moved.current = 99
          return
        }
        moved.current += Math.abs(e.clientX - old.x) + Math.abs(e.clientY - old.y)
        if (moved.current > 5) { if (!e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.setPointerCapture(e.pointerId); pan(e.clientX - old.x, e.clientY - old.y) }
      }}
      onPointerUp={drop} onPointerCancel={drop} onPointerLeave={e => { if (!e.currentTarget.hasPointerCapture(e.pointerId)) drop(e) }}
      onDoubleClick={e => { const r = box.current!.getBoundingClientRect(); zoom(2, e.clientX - r.left, e.clientY - r.top) }}>
      {at && <svg aria-hidden width={size.w} height={size.h}>
        <g transform={`translate(${size.w / 2 - at.x * at.w} ${size.h / 2 - at.y * at.w}) scale(${at.w / UNIT})`}><path d={land} vectorEffect="non-scaling-stroke" /></g></svg>}
      {pins.map(p => (
        <button key={p.towns[0].key} className="pin" style={{ left: p.x, top: p.y }} title={p.towns.map(t => t.name).slice(0, 6).join(', ')}
          onClick={() => { if (moved.current > 5) return; if (p.towns.length > 1 && at!.w < MOST / 2) setView(fit(p.towns)); else go(`/library?place=${p.towns[0].key}`) }}>
          <span><img src={thumb(p.towns[0].covers[0])} alt="" draggable={false} /><b>{n(p.count)}</b></span>
          <em>{p.towns[0].name}{p.towns.length > 1 && ` and ${p.towns.length - 1} more`}</em></button>))}
      <div className="zoom"><button onClick={() => zoom(1.7)} aria-label="Zoom in">+</button><button onClick={() => zoom(1 / 1.7)} aria-label="Zoom out">−</button>
        {view && <button className="whole" onClick={() => setView(null)}>Start again</button>}</div>
    </div>
  )
}

// --- the page -------------------------------------------------------------------------------------

const dates = (a: number, b: number) => {
  const [x, y] = [day(a), day(b)]
  if (x === y) return x
  const [s, e] = [new Date(a * 1000), new Date(b * 1000)]
  const same = s.getFullYear() === e.getFullYear()
  return `${s.toLocaleDateString(undefined, { day: 'numeric', ...(same && s.getMonth() === e.getMonth() ? {} : { month: 'short' }), ...(same ? {} : { year: 'numeric' }) })} to ${e.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })}`
}

export function PlacesView({ jobs }: { jobs: Job[] }) {
  const { data } = useData<Facets>('/facets')
  const { data: trips } = useData<Trip[]>('/trips')
  const { run, busy } = useAction()
  const [all, setAll] = useState(false)
  const [where, setWhere] = useState('')
  if (!data) return <p className="quiet pad">Loading…</p>
  const places = data.places
  const total = places.reduce((s, p) => s + p.count, 0)
  const regions = [...places.reduce((m, p) => {
    const key = p.region_key && p.region ? p.region_key : p.country_key
    const r = m.get(key) ?? { key, name: p.region || p.country, count: 0 }
    r.count += p.count
    return m.set(key, r)
  }, new Map<string, { key: string; name: string; count: number }>()).values()].sort((a, b) => b.count - a.count)
  const region = regions.find(r => r.key === where)
  const listed = places.filter(p => !where || p.region_key === where || p.country_key === where)
  if (!places.length) return (
    <>
      <header className="head"><h1>Places</h1></header>
      <Working jobs={jobs} kinds={['dates', 'scan']} />
      <Empty title="No places yet" action={<button className="primary" disabled={busy || jobs.some(j => j.kind === 'dates')} onClick={() => run(() => post('/dates/start'))}>Find places</button>}>
        Phones and cameras can save the position with each photo. VisageFolio reads it, works out the photos taken around the same time,
        and names the towns on this computer. You can also open any photo and set its place yourself.</Empty>
    </>)
  return (
    <>
      <header className="head"><h1>Places</h1><p>{plural(total, 'photo')} from {plural(places.length, 'town')}</p></header>
      <Working jobs={jobs} kinds={['dates', 'scan']} />
      <WorldMap places={places} />
      {!!trips?.length && <section><h2>Trips</h2>
        <Mosaics tiles={trips.map(t => ({ name: t.name, count: t.count, covers: t.covers, note: dates(t.start, t.end), trip: true,
          query: `since=${Math.floor(t.start)}&until=${Math.ceil(t.end) + 1}` }))} /></section>}
      <section><h2>Towns</h2>
        {regions.length > 1 && <div className="tabs" role="group" aria-label="Region">
          <button aria-pressed={!where} onClick={() => setWhere('')}>Everywhere</button>
          {regions.slice(0, 7).map(r => <button key={r.key} aria-pressed={where === r.key} onClick={() => setWhere(r.key)}>{r.name} ({n(r.count)})</button>)}</div>}
        {region && <div className="row"><a className="button" href={`#/library?place=${region.key}`}>Open all {plural(region.count, 'photo')} from {region.name}</a>
          <HideAll name={region.name} query={`place=${region.key}`} /></div>}
        <Mosaics tiles={listed.slice(0, all ? undefined : 12).map(p => ({ name: p.name, count: p.count, covers: p.covers, note: p.region || p.country, query: `place=${p.key}` }))} />
        {listed.length > 12 && <button className="more" onClick={() => setAll(!all)}>{all ? 'Show fewer towns' : `Show all ${n(listed.length)} towns`}</button>}
      </section>
      <p className="quiet">Try “temple in {places[0].name}” in the search box to mix a place with what a photo shows. Town names come from GeoNames and the map from Natural Earth. Both are stored on this computer.</p>
    </>
  )
}

// --- one photo's place ----------------------------------------------------------------------------

/** Say where photos were taken. Choosing nothing says it is not known. */
export function PlacePicker({ ids, onClose, onDone }: { ids: number[]; onClose: () => void; onDone?: () => void }) {
  const { run, busy } = useAction()
  const [text, setText] = useState('')
  const [found, setFound] = useState<Town[]>([])
  const [bad, setBad] = useState('')
  useEffect(() => {
    if (!text.trim()) { setFound([]); return }
    let live = true
    const t = setTimeout(() => get<Town[]>(`/places/find?q=${encodeURIComponent(text.trim())}`).then(x => { if (live) { setFound(x); setBad(x.length ? '' : 'No town starts with that. Try a larger one nearby.') } },
      e => live && setBad(e.message)), 180)
    return () => { live = false; clearTimeout(t) }
  }, [text])
  const pick = (place: number | null, done: string) => run(() => post('/photos/place', { ids, place }), done).then(ok => { if (ok) { onClose(); onDone?.() } })
  const these = ids.length === 1 ? 'this photo' : plural(ids.length, 'photo')
  return (
    <Dialog title={`Where was ${ids.length === 1 ? 'this photo' : 'these photos'} taken?`} onClose={onClose}>
      <label className="field">Town or city<input value={text} onChange={e => setText(e.target.value)} placeholder="Start typing a name" /></label>
      {bad && text && <p className="quiet">{bad}</p>}
      <ul className="towns">{found.map(t => <li key={t.id}><button disabled={busy} onClick={() => pick(t.id, `Set ${these} to ${t.name}.`)}>
        <strong>{t.name}</strong><span>{[t.region, t.country].filter(Boolean).join(', ')}</span></button></li>)}</ul>
      <footer><button disabled={busy} onClick={() => pick(null, `Removed the place from ${these}.`)}>Place not known</button><button onClick={onClose}>Cancel</button></footer>
    </Dialog>
  )
}

const HOW: Record<string, string> = {
  gps: 'Recorded by the camera', copy: 'Taken from another copy of this photo',
  near: 'Worked out from photos taken around the same time', you: 'Set by you',
}
export function PhotoPlace({ p, onLeave, onChange }: { p: PhotoDetail; onLeave: (hash: string) => void; onChange: () => void }) {
  const [picking, setPicking] = useState(false)
  const w = p.place
  return <>{w ? <>{w.name ? <button className="link" onClick={() => onLeave(`/library?place=${w.id}`)}>{[w.name, w.region].filter(Boolean).join(', ')}</button> : `${w.lat.toFixed(3)}, ${w.lon.toFixed(3)}`}
    <span className="how">{HOW[w.how]}</span></> : 'Not known'} <button className="link" onClick={() => setPicking(true)}>{w ? 'Change' : 'Set place'}</button>
    {picking && <PlacePicker ids={[p.id]} onClose={() => setPicking(false)} onDone={onChange} />}</>
}
