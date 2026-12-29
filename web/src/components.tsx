import { createContext, memo, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { askPhoto, bytes, clip, day, del, download, droppedFiles, face, full, get, length, n, patch, plural, post, things, thumb, when } from './api'
import { ICON } from './icons'
import { PhotoPlace, PlacePicker } from './places'
import { Rail, type Days } from './rail'
import { VaultPicker } from './vault'
import type { AlbumKind, Browse, FaceBox, Facets, Found, Person, PhotoDetail, PhotoItem, Status } from './api'

// --- shared state ---------------------------------------------------------------------------------

export interface Shared {
  people: Person[]
  status: Status | null
  tick: number                                  // grows whenever a job finishes or data changes
  refresh: () => void
  notify: (text: string, bad?: boolean) => void
  go: (hash: string) => void
  vault: boolean                                // whether the vault shows at all; it never does until asked for
  unlocked: boolean                             // whether it is open as well, so whole people, places and albums can move in
  hideVault: () => void
}
export const Ctx = createContext<Shared>(null!)
export const useApp = () => useContext(Ctx)

/** Load data, reloading when any dependency or the shared tick changes. Keeps old data while reloading. */
export function useData<T>(url: string | null, deps: unknown[] = []): { data: T | null; error: string | null; reload: () => void } {
  const { tick } = useApp()
  const [state, set] = useState<{ url: string | null; data: T | null; error: string | null }>({ url, data: null, error: null })
  const [again, setAgain] = useState(0)
  useEffect(() => {
    if (!url) return
    let live = true
    get<T>(url).then(
      data => live && set({ url, data, error: null }),
      e => live && set(s => ({ url, data: s.url === url ? s.data : null, error: e.message })),
    )
    return () => { live = false }
  }, [url, tick, again, ...deps])
  const reload = useCallback(() => setAgain(x => x + 1), [])
  return { data: state.url === url ? state.data : null, error: state.error, reload }
}

export function useAction() {
  const { notify, refresh } = useApp()
  const [busy, setBusy] = useState(false)
  const run = async (fn: () => Promise<unknown>, done?: string) => {
    setBusy(true)
    try {
      await fn()
      if (done) notify(done)
      refresh()
      return true
    } catch (e) {
      notify((e as Error).message, true)
      return false
    } finally {
      setBusy(false)
    }
  }
  return { busy, run }
}

// --- people's colours -----------------------------------------------------------------------------

/** Everyone keeps one clay colour across the app: card, page, sidebar and the ring around their face. */
export const hue = (person: number | null | undefined) => (person ? `p${(person - 1) % 8}` : '')

export function Avatar({ person, id, name }: { person: number; id: number | null; name: string }) {
  return (
    <span className={`avatar ${hue(person)}`}>
      {id ? <img src={face(id)} alt="" loading="lazy" /> : <span className="avatar-blank">{name.slice(0, 1).toUpperCase()}</span>}
    </span>
  )
}

// --- basics ---------------------------------------------------------------------------------------

export function Dialog({ title, onClose, children, wide }: { title: string; onClose: () => void; children: ReactNode; wide?: boolean }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
    ref.current?.querySelector<HTMLElement>('input:not([type]), input[type=text]')?.focus()      // a closed dialog ignores autoFocus
  }, [])
  return (
    <dialog ref={ref} className={wide ? 'dialog wide' : 'dialog'} aria-label={title}
      onCancel={e => { e.preventDefault(); onClose() }}
      onMouseDown={e => { if (e.target === ref.current) onClose() }}>
      <div className="dialog-body">
        <header><h2>{title}</h2><button className="icon" onClick={onClose} aria-label="Close">✕</button></header>
        {children}
      </div>
    </dialog>
  )
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return <div className="empty"><img src="/icon.svg" alt="" /><div><h2>{title}</h2>{children && <p>{children}</p>}{action}</div></div>
}

/** Ask before doing something, or ask for one line of text. */
export function Ask({ title, children, action, danger, initial, onDone, onClose }: {
  title: string; children?: ReactNode; action: string; danger?: boolean; initial?: string; onDone: (text: string) => void; onClose: () => void
}) {
  const [text, setText] = useState(initial ?? '')
  return (
    <Dialog title={title} onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); onClose(); onDone(text.trim()) }}>
        {children && <p>{children}</p>}
        {initial !== undefined && <input aria-label={title} autoFocus value={text} onChange={e => setText(e.target.value)} maxLength={80} />}
        <footer><button type="button" onClick={onClose}>Cancel</button>
          <button className={danger ? 'no' : 'primary'} disabled={initial !== undefined && !text.trim()}>{action}</button></footer>
      </form>
    </Dialog>
  )
}

/** Drop photos or whole folders, or click to choose. */
export function DropZone({ onFiles, children, compact }: { onFiles: (f: File[]) => void; children: ReactNode; compact?: boolean }) {
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  return (
    <button type="button" className={`drop${over ? ' over' : ''}${compact ? ' compact' : ''}`}
      onClick={() => input.current?.click()}
      onDragOver={e => { e.preventDefault(); setOver(true) }}
      onDragLeave={() => setOver(false)}
      onDrop={async e => { e.preventDefault(); setOver(false); onFiles(await droppedFiles(e.dataTransfer)) }}>
      {children}
      <input ref={input} type="file" multiple hidden accept="image/*,.heic,.heif" onClick={e => e.stopPropagation()}
        onChange={e => { onFiles([...(e.target.files ?? [])]); e.target.value = '' }} />
    </button>
  )
}

export function FolderPicker({ title, action, onPick, onClose, start, naming, children }: {
  children?: ReactNode; title: string; action: string; start?: string; naming?: boolean; onPick: (path: string) => void; onClose: () => void
}) {
  const [path, setPath] = useState(start ?? '')
  const [data, setData] = useState<Browse | null>(null)
  const [error, setError] = useState('')
  const [sub, setSub] = useState('')
  useEffect(() => {
    get<Browse>('/browse?path=' + encodeURIComponent(path)).then(
      d => { setData(d); setError('') },
      e => { setError(e.message); if (path) setPath('') })
  }, [path])
  const chosen = data ? (naming && sub.trim() ? `${data.path.replace(/\/$/, '')}/${sub.trim()}` : data.path) : ''
  return (
    <Dialog title={title} onClose={onClose} wide>
      {children}
      <nav className="places" aria-label="Places">
        {data?.places.map(p => <button key={p.path} className="chip" onClick={() => setPath(p.path)}>{p.name}</button>)}
      </nav>
      <p className="path">{data?.path ?? '…'}{data && data.images > 0 && <span> ({plural(data.images, 'photo')} here)</span>}</p>
      {error && <p className="bad" role="alert">{error}</p>}
      <ul className="dirs">
        {data?.parent && <li><button onClick={() => setPath(data.parent!)}>Up one level</button></li>}
        {data?.dirs.map(d => <li key={d}><button onClick={() => setPath(data.path.replace(/\/$/, '') + '/' + d)}>{d}</button></li>)}
        {data && !data.dirs.length && <li className="quiet">No folders inside this one.</li>}
      </ul>
      {naming && <label className="field">New folder inside it (optional)
        <input value={sub} onChange={e => setSub(e.target.value.replace(/[/\\]/g, ''))} placeholder="Sorted by person" /></label>}
      <footer><button onClick={onClose}>Cancel</button>
        <button className="primary" disabled={!data} onClick={() => onPick(chosen)}>{action}</button></footer>
    </Dialog>
  )
}

// --- icons -----------------------------------------------------------------------------------------

const PATHS = {
  down: 'M12 3a1.500 1.500 0 0 1 1.500 1.500v7.200l2-2a1.500 1.500 0 0 1 2.100 2.100l-4.500 4.500a1.500 1.500 0 0 1-2.200 0l-4.500-4.500a1.500 1.500 0 0 1 2.100-2.100l2 2V4.500A1.500 1.500 0 0 1 12 3ZM5 18h14a1.500 1.500 0 0 1 0 3H5a1.500 1.500 0 0 1 0-3Z',
  lock: ICON.vault,
  trash: ICON.trash,
  heart: 'M12 20.500c-.5 0-1-.2-1.400-.5C6 16.300 2.500 13.200 2.500 9.100 2.500 6.100 4.800 4 7.500 4c1.800 0 3.400.9 4.500 2.400C13.100 4.900 14.700 4 16.500 4c2.700 0 5 2.100 5 5.100 0 4.100-3.500 7.200-8.100 10.900-.4.3-.9.5-1.400.5Z',
  pin: 'M8.500 2h7a1.500 1.500 0 0 1 .5 2.900V10l2.600 2.700A1.400 1.400 0 0 1 17.600 15H13.500v5.500a1.500 1.500 0 0 1-3 0V15H6.400a1.400 1.400 0 0 1-1-2.300L8 10V4.900A1.500 1.500 0 0 1 8.500 2Z',
  plus: 'M12 4a1.500 1.500 0 0 1 1.500 1.500v5h5a1.500 1.500 0 0 1 0 3h-5v5a1.500 1.500 0 0 1-3 0v-5h-5a1.500 1.500 0 0 1 0-3h5v-5A1.500 1.500 0 0 1 12 4Z',
  album: ICON.collections,
  play: 'M7 5.800c0-1.600 1.700-2.600 3.100-1.700l9.100 6.100c1.200.8 1.200 2.700 0 3.500l-9.100 6.200C8.700 20.800 7 19.800 7 18.200Z',
  pause: 'M7.500 4A2.500 2.500 0 0 1 10 6.500v11a2.500 2.500 0 0 1-5 0v-11A2.500 2.500 0 0 1 7.500 4Zm9 0A2.500 2.500 0 0 1 19 6.500v11a2.500 2.500 0 0 1-5 0v-11A2.500 2.500 0 0 1 16.500 4Z',
  search: 'M10.500 3a7.500 7.500 0 1 0 4.400 13.600l3.700 3.700a1.500 1.500 0 0 0 2.100-2.100l-3.700-3.700A7.500 7.500 0 0 0 10.500 3Zm0 3a4.500 4.500 0 1 1 0 9 4.500 4.500 0 0 1 0-9Z',
  tick: 'M9.600 18.500c-.5 0-1-.2-1.300-.6l-4-4.200a1.700 1.700 0 0 1 2.500-2.400l2.700 2.900 7.600-8.500a1.700 1.700 0 0 1 2.600 2.300l-8.800 9.900c-.3.4-.8.6-1.300.6Z',
}
export const Icon = ({ name }: { name: keyof typeof PATHS }) => <svg className="ico" viewBox="0 0 24 24" aria-hidden><path d={PATHS[name]} fillRule="evenodd" /></svg>

/** A filter: a list to choose one thing from. */
export function Pick({ label, value, options, groups, onChange }: { label: string; value: string; options: [string, string][]; groups?: [string, [string, string][]][]; onChange: (v: string) => void }) {
  return <select aria-label={label} className={value ? 'on' : ''} value={value} onChange={e => onChange(e.target.value)}>
    {options.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
    {groups?.map(([name, list]) => <optgroup key={name} label={name}>{list.map(([v, t]) => <option key={v} value={v}>{t}</option>)}</optgroup>)}</select>
}

// --- photo grid -----------------------------------------------------------------------------------

/** The two places deleted photos can be. */
export type Pile = 'trash' | 'hidden'

const PAGE = 120
const BLOCK = 500

/** The first photo below the top edge of the window. */
function topmost(): HTMLElement | null {
  const main = document.getElementById('main')!.getBoundingClientRect()
  for (let y = 100; y < innerHeight; y += 45) {
    const x = document.elementsFromPoint(main.left + Math.min(main.width / 4, 160), y).find(e => (e as HTMLElement).dataset?.at !== undefined)
    if (x) return x as HTMLElement
  }
  return null
}

/** Photos fade in once they are really there. */
const shown = (e: { currentTarget: HTMLElement }) => e.currentTarget.classList.add('in')

const Frame = memo(function Frame({ p, at, chosen, choosing, weigh, onOpen, onChoose, onHeart }: {
  p: PhotoItem; at: number; chosen: boolean; choosing: boolean; weigh?: boolean
  onOpen: (id: number) => void; onChoose: (id: number, range: boolean) => void; onHeart: (p: PhotoItem) => void
}) {
  const ratio = p.w && p.h ? Math.min(Math.max(p.w / p.h, 0.5), 2.6) : 1.4
  if (p.error) return <div className="frame" data-at={at} style={{ flexGrow: ratio, flexBasis: `calc(${ratio} * var(--row, 11rem))`, aspectRatio: ratio }}><span className="unreadable"><b>{p.name}</b>{p.error}</span></div>
  return (
    <div className={`frame${chosen ? ' chosen' : ''}${choosing ? ' choosing' : ''}`} data-at={at} style={{ flexGrow: ratio, flexBasis: `calc(${ratio} * var(--row, 11rem))`, aspectRatio: ratio }}>
      <button className="see" title={p.name} aria-label={choosing ? `Select ${p.name}` : p.name} aria-pressed={choosing ? chosen : undefined}
        onClick={e => (choosing || e.shiftKey || e.ctrlKey || e.metaKey ? onChoose(p.id, e.shiftKey) : onOpen(p.id))}>
        <img className="dev" src={thumb(p.id)} loading="lazy" decoding="async" alt="" onLoad={shown} onError={shown} />
        {p.d !== null && <span className="long"><Icon name="play" />{length(p.d)}</span>}{weigh && <span className="long heavy">{bytes(p.s)}</span>}</button>
      <button className="pick" aria-label={`Select ${p.name}`} aria-pressed={chosen} onClick={e => onChoose(p.id, e.shiftKey)}><Icon name="tick" /></button>
      <button className="love" aria-label={`Favourite ${p.name}`} aria-pressed={p.fav} onClick={() => onHeart(p)}><Icon name="heart" /></button>
    </div>
  )
})

/** Every photo that fits the query, with viewing, choosing and acting on many at once. */
export function PhotoGrid({ query, empty, person, album, ranked, weigh, bin, onFound, noun = 'photo' }: {
  noun?: 'photo' | 'video'; query: string; empty: ReactNode; person?: Person; album?: number; ranked?: boolean; weigh?: boolean; bin?: Pile; onFound?: (f: Found) => void
}) {
  const { tick, notify, refresh } = useApp()
  const [{ items, first }, setShown] = useState<{ items: PhotoItem[]; first: number }>({ items: [], first: 0 })      // first: how many come before these
  const [total, setTotal] = useState<number | null>(null)
  const [chosen, setChosen] = useState<ReadonlySet<number>>(new Set())
  const [selecting, setSelecting] = useState(false)
  const anchor = useRef<number | null>(null)
  const end = useRef<HTMLDivElement>(null)
  const loading = useRef(false)
  const start = useRef<HTMLDivElement>(null)
  const list = useRef(items), before = useRef(first)
  list.current = items
  before.current = first
  const dated = !ranked && !bin
  const { data: line } = useData<{ days: Days }>(dated ? `/timeline?${query}` : null)
  const [at, setAt] = useState(0)
  const hold = useRef<{ at: number; top: number } | null>(null)      // a photo that must stay put, or arrive here, after the next change
  const { open, viewer } = useViewer(items)
  const choosing = selecting || chosen.size > 0
  const leave = () => { setChosen(new Set()); setSelecting(false) }

  useEffect(() => {
    let live = true
    // Reload what is already on screen, so the page does not jump when a job finishes.
    const reload = async () => {
      const want = Math.max(list.current.length, PAGE), skip = before.current
      const parts = await Promise.all(Array.from({ length: Math.ceil(want / BLOCK) }, (_, i) =>
        get<Found>(`/photos?${query}&limit=${Math.min(BLOCK, want - i * BLOCK)}&offset=${skip + i * BLOCK}`)))
      if (!live) return
      const seen = new Set<number>()
      const all = parts.flatMap(d => d.items).filter(x => !seen.has(x.id) && seen.add(x.id))
      setShown(all.length || !skip ? { items: all, first: skip } : { items: (await get<Found>(`/photos?${query}&limit=${PAGE}`)).items, first: 0 })
      setTotal(parts[0].total)
      setChosen(c => (c.size ? new Set([...c].filter(x => seen.has(x))) : c))
      onFound?.(parts[0])
    }
    reload().catch(e => live && notify(e.message, true))
    return () => { live = false }
  }, [query, tick])

  useEffect(() => {
    if (!end.current || total === null || first + items.length >= total) return
    const io = new IntersectionObserver(async ([e]) => {
      if (!e.isIntersecting || loading.current) return
      loading.current = true
      try {
        const d = await get<Found>(`/photos?${query}&limit=${PAGE}&offset=${before.current + list.current.length}`)
        setShown(old => { const seen = new Set(old.items.map(x => x.id)); return { ...old, items: [...old.items, ...d.items.filter(x => !seen.has(x.id))] } })
        setTotal(d.items.length ? d.total : before.current + list.current.length)
      } catch (err) { notify((err as Error).message, true) } finally { loading.current = false }
    }, { rootMargin: '1200px' })
    io.observe(end.current)
    return () => io.disconnect()
  }, [items.length, first, total, query])

  // After a jump to a date, earlier pages load as you scroll up. The photo you are looking at stays where it is.
  useEffect(() => {
    if (!start.current || !first) return
    const io = new IntersectionObserver(async ([e]) => {
      if (!e.isIntersecting || loading.current) return
      loading.current = true
      try {
        const from = Math.max(before.current - PAGE, 0)
        const d = await get<Found>(`/photos?${query}&limit=${before.current - from}&offset=${from}`)
        const top = topmost()
        if (top) hold.current = { at: Number(top.dataset.at), top: top.getBoundingClientRect().top }
        setShown(old => { const seen = new Set(old.items.map(x => x.id)); return { items: [...d.items.filter(x => !seen.has(x.id)), ...old.items], first: from } })
      } catch (err) { notify((err as Error).message, true) } finally { loading.current = false }
    }, { rootMargin: '900px' })
    io.observe(start.current)
    return () => io.disconnect()
  }, [first, query])
  useLayoutEffect(() => {
    const to = hold.current
    hold.current = null
    const el = to && document.querySelector(`.frame[data-at='${to.at}']`)
    if (el) scrollBy({ top: el.getBoundingClientRect().top - to.top, behavior: 'instant' })
  }, [items])
  useEffect(() => {
    if (!dated) return
    let due = 0
    const look = () => { due ||= requestAnimationFrame(() => { due = 0; const x = topmost(); if (x) setAt(Number(x.dataset.at)) }) }
    look()
    addEventListener('scroll', look, { passive: true })
    return () => { removeEventListener('scroll', look); cancelAnimationFrame(due) }
  }, [dated, items])
  const jump = useRef(0)
  const goTo = useCallback(async (index: number) => {
    const turn = ++jump.current
    hold.current = { at: index, top: 90 }
    const here = document.querySelector(`.frame[data-at='${index}']`)
    if (here) { hold.current = null; scrollBy({ top: here.getBoundingClientRect().top - 90, behavior: 'instant' }); return }
    try {
      const from = Math.max(index - 30, 0)
      const d = await get<Found>(`/photos?${query}&limit=${PAGE}&offset=${from}`)
      if (turn !== jump.current) return
      hold.current = { at: Math.min(index, from + d.items.length - 1), top: 90 }
      setShown({ items: d.items, first: from })
      setTotal(d.total)
    } catch (err) { notify((err as Error).message, true) }
  }, [query, notify])

  useEffect(() => {
    if (!choosing) return
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape' && !document.querySelector('dialog[open]')) leave() }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [choosing])

  const choose = useCallback((id: number, range: boolean) => {
    const ids = list.current.map(p => p.id)
    const from = anchor.current === null ? -1 : ids.indexOf(anchor.current), to = ids.indexOf(id)
    anchor.current = id
    setChosen(old => {
      const next = new Set(old)
      if (range && from >= 0) ids.slice(Math.min(from, to), Math.max(from, to) + 1).forEach(x => next.add(x))
      else if (!next.delete(id)) next.add(id)
      return next
    })
  }, [])
  const heart = useCallback((p: PhotoItem) => {
    const on = !p.fav
    const mark = (fav: boolean) => setShown(old => ({ ...old, items: old.items.map(x => (x.id === p.id ? { ...x, fav } : x)) }))
    mark(on)
    post('/photos/favourite', { ids: [p.id], on }).catch(e => { mark(!on); notify(e.message, true) })
  }, [notify])

  if (total === null) return <p className="quiet pad">{ranked || query.startsWith('q=') ? 'Searching…' : 'Loading photos…'}</p>
  if (!total) return <>{empty}</>

  const months: [string, PhotoItem[]][] = []
  const place = new Map(items.map((p, i) => [p.id, first + i]))
  for (const p of items) {
    const m = ranked ? '' : p.t ? new Date(p.t * 1000).toLocaleDateString(undefined, { month: 'long', year: 'numeric' }) : 'No date'
    if (months.at(-1)?.[0] === m) months.at(-1)![1].push(p)
    else months.push([m, [p]])
  }
  const toggleAll = (ps: PhotoItem[], on: boolean) => setChosen(old => {
    const next = new Set(old)
    ps.forEach(p => { if (!p.error) on ? next.add(p.id) : next.delete(p.id) })
    return next
  })
  const usable = items.filter(p => !p.error)
  return (
    <>
      {dated && !!line?.days.length && total > PAGE / 2 && <Rail days={line.days} at={at} onGo={goTo} />}
      {usable.length > 0 && <div className="selecting"><button aria-pressed={choosing} onClick={() => (choosing ? leave() : setSelecting(true))}><Icon name="tick" />{choosing ? 'Stop selecting' : `Select ${noun}s`}</button></div>}
      {first > 0 && <div ref={start} />}
      {months.map(([m, ps]) => {
        const whole = chosen.size > 0 && ps.every(p => p.error || chosen.has(p.id))
        return (
          <section key={m} className="month">
            {m && <header><h3>{m}</h3><button className="link" onClick={() => toggleAll(ps, !whole)}>{whole ? 'Clear' : 'Select'}</button></header>}
            <div className="sheet">
              {ps.map(p => <Frame key={p.id} p={p} at={place.get(p.id)!} chosen={chosen.has(p.id)} choosing={choosing} weigh={weigh} onOpen={open} onChoose={choose} onHeart={heart} />)}
              <span className="filler" />
            </div>
          </section>)
      })}
      <div ref={end} />
      {choosing && <Chosen noun={noun} ids={[...chosen]} person={person} album={album} bin={bin} onClear={leave} onDone={() => { leave(); refresh() }}
        all={chosen.size < usable.length ? `Select all${usable.length < total ? ` ${n(usable.length)} shown` : ''}` : undefined}
        onAll={() => setChosen(new Set(usable.map(p => p.id)))} />}
      {viewer}
    </>
  )
}

/** The three ways to delete, and where each request goes. */
export type How = 'app' | 'trash' | 'erase'
const HOW: [How, string, string, string][] = [
  ['app', 'Remove from the app only', 'The original files stay in their folders. Scans will skip them.', 'Remove from app'],
  ['trash', 'Delete from the app and the original folder', 'The files move to Trash, where you can restore them.', 'Move to Trash'],
  ['erase', 'Delete permanently', 'Erases the original files now and frees the space. This cannot be undone.', 'Delete permanently'],
]
export const DELETE: Record<How, string> = { app: '/photos/hide', trash: '/photos/trash', erase: '/photos/erase' }

export function Delete({ what, children, onDone, onClose }: { what: string; children?: ReactNode; onDone: (how: How) => void; onClose: () => void }) {
  const [how, setHow] = useState<How>('trash')
  return (
    <Dialog title={`Delete ${what}?`} onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); onClose(); onDone(how) }}>
        {children && <p>{children}</p>}
        <div className="ways">{HOW.map(([v, title, text]) => (
          <label key={v} className={v === 'erase' ? 'way final' : 'way'}><input type="radio" name="how" checked={how === v} onChange={() => setHow(v)} />
            <span><strong>{title}</strong><span>{text}</span></span></label>))}</div>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className={how === 'app' ? 'primary' : 'no'}>{HOW.find(x => x[0] === how)![3]}</button></footer>
      </form>
    </Dialog>
  )
}

export const Erase = ({ what, onDone, onClose }: { what: string; onDone: () => void; onClose: () => void }) => (
  <Ask title={`Delete ${what} forever?`} action="Delete forever" danger onDone={onDone} onClose={onClose}>
    This erases from this computer and cannot be undone. Names and answers given for these faces go too.</Ask>)

/** What can be done with the chosen photos. */
function Chosen({ noun, ids, person, album, bin, all, onAll, onClear, onDone }: {
  noun: 'photo' | 'video'; ids: number[]; person?: Person; album?: number; bin?: Pile; all?: string; onAll: () => void; onClear: () => void; onDone: () => void
}) {
  const { busy, run } = useAction()
  const { vault, notify } = useApp()
  const [asking, setAsking] = useState<'vault' | 'album' | 'place' | 'file' | 'aside' | 'trash' | 'erase' | null>(null)
  const [mode, setMode] = useState<'copy' | 'move'>('copy')
  const act = (fn: () => Promise<unknown>, done?: string) => run(fn, done).then(ok => ok && onDone())
  const these = plural(ids.length, noun)
  const drop = (how: How) => act(() => post(DELETE[how], { ids }), how === 'app' ? `Removed ${these} from the app.` : undefined)
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Delete' || !ids.length || document.querySelector('dialog[open]') || (e.target as HTMLElement).closest('input')) return
      if (bin !== 'hidden') setAsking(bin ? 'erase' : 'trash')
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  })
  const count = <strong aria-live="polite">{ids.length ? these : `Click ${noun}s to select them`}</strong>
  const ends = <>{all && <button onClick={onAll}>{all}</button>}<button className="icon" onClick={onClear} aria-label="Stop selecting">✕</button></>
  if (!ids.length || bin) return (
    <div className="chosen" role="toolbar" aria-label="Selected photos">
      {count}
      {ids.length > 0 && bin === 'hidden' && <button disabled={busy} onClick={() => act(() => post('/photos/unhide', { ids }), `Brought back ${these}.`)}>Bring back</button>}
      {ids.length > 0 && bin !== 'hidden' && <><button disabled={busy} onClick={() => act(() => post('/trash/restore', { ids }))}>Restore</button>
        <button className="del" disabled={busy} onClick={() => setAsking('erase')}><Icon name="trash" />Delete forever</button></>}
      {ends}
      {asking === 'erase' && <Erase what={these} onClose={() => setAsking(null)} onDone={() => act(() => post('/trash/erase', { ids }))} />}
    </div>
  )
  return (
    <div className="chosen" role="toolbar" aria-label={`${these} selected`}>
      {count}
      <button disabled={busy} onClick={() => act(() => post('/photos/favourite', { ids }), `Added ${these} to Favourites.`)}>Favourite</button>
      <button disabled={busy} onClick={() => setAsking('album')}>Add to album</button>
      {album && <button disabled={busy} onClick={() => act(() => post(`/albums/${album}/remove`, { ids }), `Took ${these} out of the album.`)}>Remove from album</button>}
      {album && ids.length === 1 && <button disabled={busy} onClick={() => act(() => patch(`/albums/${album}`, { cover: ids[0] }), 'This is the album cover now.')}>Use as cover</button>}
      <button disabled={busy} onClick={() => download(ids).then(gone => gone && notify(`${plural(gone, 'file')} could not be found, so the download has ${n(ids.length - gone)}.`, true), e => notify(e.message, true))}><Icon name="down" />Download</button>
      {vault && <button disabled={busy} onClick={() => setAsking('vault')}><Icon name="lock" />Move to vault</button>}
      <button disabled={busy} onClick={() => setAsking('place')}>Set place</button>
      <button disabled={busy} onClick={() => setAsking('file')}>Copy or move</button>
      {person && <button disabled={busy} onClick={() => act(() => post('/photos/label', { ids, person: person.id, value: 0 }),
        `Marked ${these} as not ${person.name}. Train again to learn from this.`)}>Not {person.name}</button>}
      <button disabled={busy} onClick={() => setAsking('aside')}>Set aside</button>
      <button className="del" disabled={busy} onClick={() => setAsking('trash')}><Icon name="trash" />Delete</button>
      {ends}
      {asking === 'trash' && <Delete what={these} onClose={() => setAsking(null)} onDone={drop} />}
      {asking === 'vault' && <VaultPicker ids={ids} onClose={() => setAsking(null)} onDone={onDone} />}
      {asking === 'place' && <PlacePicker ids={ids} onClose={() => setAsking(null)} onDone={onDone} />}
      {asking === 'album' && <AlbumPicker ids={ids} onClose={() => setAsking(null)} onDone={onDone} />}
      {asking === 'aside' && <Ask title={`Set ${these} aside?`} action="Set aside" onClose={() => setAsking(null)}
        onDone={() => act(() => post('/photos/aside', { ids }))}>
        They leave your library and go to VisageFolio's “Set aside” folder. Nothing is erased, and you can put them back.</Ask>}
      {asking === 'file' && <FolderPicker title={`${mode === 'copy' ? 'Copy' : 'Move'} ${these} to a folder`} action={mode === 'copy' ? 'Copy here' : 'Move here'} naming
        onClose={() => setAsking(null)} onPick={dest => { setAsking(null); act(() => post('/photos/file', { ids, mode, dest })) }}>
        <div className="tabs" role="group" aria-label="Copy or move">
          <button aria-pressed={mode === 'copy'} onClick={() => setMode('copy')}>Copy</button>
          <button aria-pressed={mode === 'move'} onClick={() => setMode('move')}>Move</button></div>
      </FolderPicker>}
    </div>
  )
}

export function AlbumPicker({ ids, onClose, onDone }: { ids: number[]; onClose: () => void; onDone?: () => void }) {
  const { data } = useData<Facets>('/facets')
  const { busy, run } = useAction()
  const [name, setName] = useState('')
  const { notify } = useApp()
  const add = (to: string) => run(async () => {
    const r = await post<{ added: number; skipped: number; kind: AlbumKind }>('/albums', { name: to, ids })
    if (r.skipped) notify(`${r.added ? `Added ${n(r.added)} to ${to}. ` : ''}${things(r.skipped, r.kind === 'photo' ? r.skipped : 0)} did not go in, because ${to} is for ${r.kind}s only.`, true)
    else notify(`Added to ${to}.`)
  }).then(ok => { if (ok) { onClose(); onDone?.() } })
  return (
    <Dialog title="Add to album" onClose={onClose}>
      {!!data?.albums.length && <div className="who">{data.albums.map(a => (
        <button key={a.id} disabled={busy} onClick={() => add(a.name)}>{a.covers[0] ? <img src={thumb(a.covers[0])} alt="" /> : <span className="blank" />}{a.name}
          <span className="quiet">{things(a.count, a.videos)}</span></button>))}</div>}
      <form onSubmit={e => { e.preventDefault(); add(name.trim()) }}>
        <label className="field">New album<input autoFocus value={name} onChange={e => setName(e.target.value)} maxLength={80} placeholder="Goa trip" /></label>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !name.trim()}>Create album</button></footer>
      </form>
    </Dialog>
  )
}

// --- slideshow ------------------------------------------------------------------------------------

export function Slideshow({ items, start = 0, onClose }: { items: PhotoItem[]; start?: number; onClose: () => void }) {
  const shown = useMemo(() => items.filter(p => !p.error), [])
  const box = useRef<HTMLDialogElement>(null)
  const [at, setAt] = useState(Math.max(0, Math.min(start, shown.length - 1)))
  const [last, setLast] = useState<number | null>(null)
  const [playing, setPlaying] = useState(true)
  const [ready, setReady] = useState(false)
  const step = useCallback((by: number) => setAt(i => { setLast(i); return (i + by + shown.length) % shown.length }), [shown.length])
  const p = shown[at]
  useEffect(() => {
    box.current?.showModal()
    box.current?.requestFullscreen?.().catch(() => {})
    const left = () => { if (!document.fullscreenElement) onClose() }
    document.addEventListener('fullscreenchange', left)
    return () => { document.removeEventListener('fullscreenchange', left); if (document.fullscreenElement) document.exitFullscreen().catch(() => {}) }
  }, [])
  useEffect(() => {
    setReady(false)
    if (shown.length > 1) new Image().src = full(shown[(at + 1) % shown.length].id)
  }, [at])
  useEffect(() => {
    if (!playing || !ready || shown.length < 2) return
    const t = setTimeout(() => step(1), 4500)
    return () => clearTimeout(t)
  }, [playing, ready, at])
  if (!p) return null
  return (
    <dialog ref={box} className="show" aria-label="Slideshow" onCancel={e => { e.preventDefault(); onClose() }}
      onKeyDown={e => {
        if (e.key === 'ArrowRight') step(1)
        else if (e.key === 'ArrowLeft') step(-1)
        else if (e.key === ' ' && (e.target as HTMLElement).tagName !== 'BUTTON') { e.preventDefault(); setPlaying(x => !x) }
      }}>
      {last !== null && last !== at && <img key={`l${shown[last].id}`} className="under" src={full(shown[last].id)} alt="" />}
      <img key={p.id} className={`over drift${at % 4}${ready ? ' in' : ''}`} src={full(p.id)} alt={p.name} onLoad={() => setReady(true)} onError={() => setReady(true)} />
      <div className="show-bar">
        <span>{p.t ? day(p.t) : p.name}</span>
        <button className="icon" onClick={() => step(-1)} aria-label="Previous photo">‹</button>
        <button className="icon" onClick={() => setPlaying(x => !x)} aria-label={playing ? 'Pause' : 'Play'}><Icon name={playing ? 'pause' : 'play'} /></button>
        <button className="icon" onClick={() => step(1)} aria-label="Next photo">›</button>
        <button className="icon" onClick={onClose} aria-label="Close slideshow">✕</button>
      </div>
    </dialog>
  )
}

/** Opens photos from a list, one at a time or as a slideshow. */
export function useViewer(items: PhotoItem[]) {
  const [id, setId] = useState<number | null>(null)
  const [show, setShow] = useState<number | null>(null)
  const open = useCallback((x: number) => setId(x), [])
  const play = useCallback((from = 0) => { setId(null); setShow(from) }, [])
  const at = id === null ? -1 : items.findIndex(p => p.id === id)
  const near = (by: number) => { let i = at + by; while (items[i]?.error) i += by; return at >= 0 && items[i] ? () => setId(items[i].id) : undefined }
  const viewer = <>
    {id !== null && <Viewer id={id} onClose={() => setId(null)} onOpen={setId} onPlay={() => play(Math.max(at, 0))} prev={near(-1)} next={near(1)} />}
    {show !== null && items.length > 0 && <Slideshow items={items} start={show} onClose={() => setShow(null)} />}
  </>
  return { open, play, viewer }
}

/** A few photos in one line that open like any others. */
export function Strip({ items }: { items: PhotoItem[] }) {
  const { open, viewer } = useViewer(items)
  return <><div className="sheet">{items.map(p => {
    const ratio = p.w && p.h ? Math.min(Math.max(p.w / p.h, 0.6), 1.9) : 1.4
    return <div key={p.id} className="frame" style={{ flexGrow: ratio, flexBasis: `calc(${ratio} * var(--row, 11rem))`, aspectRatio: ratio }}>
      <button className="see" onClick={() => open(p.id)} aria-label={p.name}><img src={thumb(p.id)} loading="lazy" alt="" />{p.d !== null && <span className="long"><Icon name="play" />{length(p.d)}</span>}</button></div>
  })}<span className="filler" /></div>{viewer}</>
}

// --- full photo -----------------------------------------------------------------------------------

export function Marks({ faces, active, onPick }: { faces: FaceBox[]; active?: number | null; onPick?: (id: number) => void }) {
  return <>{faces.map(f => {
    const w = f.x2 - f.x1, h = f.y2 - f.y1
    const style = { left: `${(f.x1 - w * 0.22) * 100}%`, top: `${(f.y1 - h * 0.18) * 100}%`, width: `${w * 144}%`, height: `${h * 136}%` }
    return (
      <button key={f.id} className={`mark ${f.state ?? 'none'} ${hue(f.person_id)}${active === f.id ? ' active' : ''}`} style={style}
        onClick={() => onPick?.(f.id)} aria-label={f.state === 'match' ? f.name! : f.state === 'unsure' ? `Possibly ${f.name}` : 'Unnamed face'}>
        <span className="ring" />
        {f.state && <span className="mark-name">{f.state === 'unsure' ? `${f.name}?` : f.name}</span>}
      </button>
    )
  })}</>
}

/** Plays a clip. Formats the browser cannot play are converted once and kept. */
function Player({ id, name, seek }: { id: number; name: string; seek: { at: number } | null }) {
  const [state, setState] = useState<'plain' | 'convert' | 'failed'>('plain')
  const [ready, setReady] = useState(false)
  const [why, setWhy] = useState('')
  const el = useRef<HTMLVideoElement>(null)
  useEffect(() => { if (seek && el.current) { el.current.currentTime = seek.at; el.current.play().catch(() => {}) } }, [seek])
  const stuck = async () => {
    if (state === 'plain') { setState('convert'); return }
    setState('failed')
    const r = await fetch(clip(id, true)).catch(() => null)
    setWhy((r && !r.ok && (await r.json().catch(() => null))?.detail) || 'This video cannot be played here.')
  }
  if (state === 'failed') return <div className="film"><img src={full(id)} alt="" /><p>{why}</p></div>
  return (
    <div className="film">
      <video key={state} ref={el} src={clip(id, state === 'convert')} poster={full(id)} controls autoPlay={state === 'convert'} playsInline aria-label={name}
        onError={stuck} onLoadedData={() => setReady(true)}
        // Some browsers play the sound of a format they cannot show, without reporting an error.
        onLoadedMetadata={e => { if (!e.currentTarget.videoWidth) stuck() }} />
      {state === 'convert' && !ready && <p role="status">Converting this video so your browser can play it…</p>}
    </div>
  )
}

const QUESTIONS = ['Describe this photo', 'What does the text say?', 'Suggest a short caption']

/** Ask the vision model about one photo. */
function AskBox({ id }: { id: number }) {
  const { status, notify } = useApp()
  const { run, busy } = useAction()
  const [text, setText] = useState('')
  const [said, setSaid] = useState<{ q: string; a: string; live: boolean } | null>(null)
  const stop = useRef<AbortController | null>(null)
  useEffect(() => { setSaid(null); setText(''); return () => stop.current?.abort() }, [id])
  const ask = async (q: string) => {
    stop.current?.abort()
    const c = stop.current = new AbortController()
    setText('')
    setSaid({ q, a: '', live: true })
    try {
      const a = await askPhoto(id, q, c.signal, a => !c.signal.aborted && setSaid({ q, a, live: true }))
      setSaid({ q, a: a.trim(), live: false })
    } catch (e) {
      if (c.signal.aborted) return
      setSaid(null)
      notify((e as Error).message, true)
    }
  }
  if (!status) return null
  if (!status.ask) return (
    <section className="ask"><h3>Ask about this photo</h3>
      <p>Get descriptions, captions and answers from a model on your own graphics card. It is a one-time 4.6 GB download.</p>
      <button disabled={busy} onClick={() => run(() => post('/ask/start'))}>Turn on photo questions</button></section>)
  return (
    <section className="ask">
      <h3>Ask about this photo</h3>
      {said ? <div className="said-so" aria-live="polite"><strong>{said.q}</strong>
        <p>{said.a || 'Looking at the photo…'}</p>
        {said.live ? <button className="link" onClick={() => { stop.current?.abort(); setSaid(s => s && (s.a ? { ...s, live: false } : null)) }}>Stop</button>
          : <button className="link" onClick={() => navigator.clipboard.writeText(said.a).then(() => notify('Copied.'))}>Copy answer</button>}</div>
        : <div className="ideas">{QUESTIONS.map(q => <button key={q} onClick={() => ask(q)}>{q}</button>)}</div>}
      <form onSubmit={e => { e.preventDefault(); if (text.trim()) ask(text.trim()) }}>
        <input type="text" aria-label="Your question" value={text} onChange={e => setText(e.target.value)} maxLength={1000} placeholder="What is on the table?" />
        <button disabled={!text.trim() || said?.live}>Ask</button></form>
      {said && !said.live && <p className="quiet">Answers can be wrong. Check anything that matters.</p>}
    </section>
  )
}

const KNOWN: Record<string, string> = {
  camera: 'Recorded by the camera', printed: 'Read from the date printed on the photo', copy: 'Taken from another copy of this photo',
  alike: 'Taken from a photo of the same moment', name: 'Taken from the file name', file: 'From the file itself, so it may be wrong',
}
const Taken = ({ p }: { p: PhotoDetail }) => p.t ? <>{when(p.t)}{p.how && <span className="how">{KNOWN[p.how]}</span>}</>
  : <>Not known<span className="how">The file was saved on {day(p.saved)}, but nothing in it says when the photo was taken</span></>

function Viewer({ id, onClose, onOpen, onPlay, prev, next }: {
  id: number; onClose: () => void; onOpen: (id: number) => void; onPlay: () => void; prev?: () => void; next?: () => void
}) {
  const { people, go, notify, vault } = useApp()
  const [locking, setLocking] = useState(false)
  const { data, error, reload } = useData<PhotoDetail>(`/photos/${id}`)
  const [picked, setPicked] = useState<number | null>(null)
  const { busy, run } = useAction()
  const [name, setName] = useState('')
  const [album, setAlbum] = useState(false)
  const [asking, setAsking] = useState(false)
  const [zoom, setZoom] = useState<{ x: number; y: number } | null>(null)
  const [seek, setSeek] = useState<{ at: number } | null>(null)
  const { data: alike } = useData<PhotoItem[]>(`/photos/${id}/similar?limit=9`)
  const film = data !== null && data.duration !== null
  useEffect(() => { setPicked(null); setZoom(null); setSeek(null) }, [id])
  /** Do something that takes this photo off the page, then show the one beside it. */
  const part = (url: string) => { const then = next ?? prev ?? onClose; run(() => post(url, { ids: [id] })).then(ok => ok && then()) }
  const love = () => run(() => post('/photos/favourite', { ids: [id], on: !data?.fav }))
  const point = (e: React.MouseEvent) => {
    const r = e.currentTarget.getBoundingClientRect()
    return { x: ((e.clientX - r.left) / r.width) * 100, y: ((e.clientY - r.top) / r.height) * 100 }
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (asking || album || locking || ['INPUT', 'VIDEO'].includes((e.target as HTMLElement).tagName)) return
      if (e.key === 'Delete' && data && !data.hidden) setAsking(true)
      if (e.key === 'ArrowLeft') prev?.()
      if (e.key === 'ArrowRight') next?.()
      if (e.key.toLowerCase() === 'f' && !e.ctrlKey && !e.metaKey) love()
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  })
  const f = data?.faces.find(x => x.id === picked)
  const assign = (person: number, value: number) =>
    run(() => post(`/people/${person}/labels`, { labels: [{ face_id: picked, value }] })).then(ok => { if (ok) { setPicked(null); reload() } })
  const create = async () => {
    await run(async () => {
      const p = await post<Person>('/people', { name })
      await post(`/people/${p.id}/labels`, { labels: [{ face_id: picked, value: 1 }] })
      setName('')
      setPicked(null)
    }, `Added ${name}. Add a few more photos of them so VisageFolio can learn the face.`)
    reload()
  }
  return (
    <Dialog title={data?.name ?? 'Photo'} onClose={onClose} wide>
      <div className="viewer">
        <div className="stage">{film ? <Player key={id} id={id} name={data.name} seek={seek} /> : <div className={zoom ? 'room zoomed' : 'room'} onDoubleClick={e => setZoom(zoom ? null : point(e))}
          onMouseMove={e => zoom && setZoom(point(e))}>
          {error ? <p className="bad">{error}</p> : data && (
            <div className="photo" style={{ aspectRatio: `${data.w} / ${data.h}`, '--ratio': data.w / data.h,
              ...(zoom && { transform: 'scale(3)', transformOrigin: `${zoom.x}% ${zoom.y}%` }) } as React.CSSProperties}>
              <img src={full(id)} alt={data.name} />
              {!zoom && !data.trash && <Marks faces={data.faces} active={picked} onPick={setPicked} />}
            </div>)}</div>}
          <button className="turn left" onClick={prev} disabled={!prev} aria-label="Previous photo">‹</button>
          <button className="turn right" onClick={next} disabled={!next} aria-label="Next photo">›</button>
        </div>
        <aside>
          {f ? (
            <>
              <img className={`face-big ${hue(f.person_id)}`} src={face(f.id)} alt="" />
              <button className="link" onClick={() => setPicked(null)}>Back to the {film ? 'video' : 'photo'}</button>
              {f.state === 'match' && <p><strong>{f.name}</strong> {f.confirmed ? '(you confirmed this)' : `(${Math.floor(f.conf! * 100)}% sure)`}</p>}
              {f.state === 'unsure' && <p>This may be <strong>{f.name}</strong>.</p>}
              {f.state && !f.confirmed && <button className="primary" disabled={busy} onClick={() => assign(f.person_id!, 1)}>Yes, this is {f.name}</button>}
              {f.state && <button disabled={busy} onClick={() => assign(f.person_id!, 0)}>Not {f.name}</button>}
              <h3>{f.state ? 'Someone else?' : 'Who is this?'}</h3>
              <div className="who">
                {people.filter(p => p.id !== f.person_id).map(p => (
                  <button key={p.id} disabled={busy} onClick={() => assign(p.id, 1)}><Avatar person={p.id} id={p.cover} name={p.name} />{p.name}</button>))}
              </div>
              <form onSubmit={e => { e.preventDefault(); create() }}>
                <label className="field">New person<input value={name} onChange={e => setName(e.target.value)} placeholder="Name" /></label>
                <button disabled={busy || !name.trim()}>Add person</button>
              </form>
            </>
          ) : data?.hidden ? (
            <>
              <p>You removed this {film ? 'video' : 'photo'} from the app. The file is still in its folder.</p>
              <button className="primary" disabled={busy} onClick={() => part('/photos/unhide')}>Bring back</button>
              <dl><dt>Taken</dt><dd><Taken p={data} /></dd><dt>File</dt><dd className="path">{data.path}</dd></dl>
            </>
          ) : data?.trash ? (
            <>
              <p>This {film ? 'video' : 'photo'} is in Trash.</p>
              <div className="row"><button className="primary" disabled={busy} onClick={() => part('/trash/restore')}>Restore</button>
                <button className="no" disabled={busy} onClick={() => setAsking(true)}><Icon name="trash" />Delete forever</button></div>
              <dl><dt>Taken</dt><dd><Taken p={data} /></dd><dt>Size</dt><dd>{n(data.w)} × {n(data.h)}, {bytes(data.size)}</dd></dl>
              {asking && <Erase what={film ? 'this video' : 'this photo'} onClose={() => setAsking(false)} onDone={() => part('/trash/erase')} />}
            </>
          ) : data && (
            <>
              <div className="deeds">
                <button className={data.fav ? 'loved' : ''} aria-pressed={data.fav} disabled={busy} onClick={love}><Icon name="heart" />Favourite</button>
                <button onClick={() => setAlbum(true)}>Add to album</button>
                <button onClick={onPlay}><Icon name="play" />Slideshow</button>
                <button onClick={() => download([id]).catch(e => notify(e.message, true))}><Icon name="down" />Download</button>
                {vault && <button onClick={() => setLocking(true)}><Icon name="lock" />Move to vault</button>}
                <button disabled={busy} onClick={() => setAsking(true)}><Icon name="trash" />Delete</button>
              </div>
              {film ? data.faces.length > 0 && <><h3>Who appears</h3><ul className="cast">{data.faces.map(x => (
                <li key={x.id}><button className="who-is" onClick={() => setPicked(x.id)}><img className={hue(x.person_id)} src={face(x.id)} alt="" loading="lazy" />
                  {x.state === 'match' ? x.name : x.state === 'unsure' ? `${x.name}?` : 'Unnamed'}</button>
                  <button className="link" onClick={() => setSeek({ at: x.at ?? 0 })} aria-label={`Play from ${length(x.at ?? 0)}`}>{length(x.at ?? 0)}</button></li>))}</ul></>
                : <p>{data.faces.length ? `${plural(data.faces.length, 'face')} found. Choose one to name or correct it. Double-click to zoom.` : 'No faces were found in this photo. Double-click to zoom.'}</p>}
              {!film && <AskBox id={id} />}
              {data.text && <section className="written"><h3>Text in this photo</h3><p>{data.text}</p>
                <button className="link" onClick={() => navigator.clipboard.writeText(data.text!).then(() => notify('Copied.'))}>Copy text</button></section>}
              {[...new Map(data.faces.filter(x => x.state === 'match').map(x => [x.person_id, x])).values()].map(x => (
                <button key={x.person_id} onClick={() => { onClose(); go(`/people/${x.person_id}`) }}>Open {x.name}</button>))}
              <dl><dt>Taken</dt><dd><Taken p={data} /></dd>{film && <><dt>Length</dt><dd>{length(data.duration!)}</dd></>}<dt>Place</dt><dd><PhotoPlace p={data} onChange={reload} onLeave={h => { onClose(); go(h) }} /></dd><dt>Size</dt><dd>{n(data.w)} × {n(data.h)}, {bytes(data.size)}</dd>{data.tag && <><dt>Collection</dt><dd><button className="link" onClick={() => { onClose(); go(`/library?tag=${encodeURIComponent(data.tag!)}`) }}>{data.tag}</button></dd></>}
                {data.albums.length > 0 && <><dt>In your albums</dt><dd>{data.albums.map(a => a.name).join(', ')}</dd></>}
                <dt>File</dt><dd className="path">{data.path}</dd></dl>
              {!!alike?.length && <><h3>More like this</h3><div className="alike">{alike.map(x => (
                <button key={x.id} onClick={() => onOpen(x.id)} aria-label={x.name}><img src={thumb(x.id)} alt="" loading="lazy" /></button>))}</div></>}
              {asking && <Delete what={film ? 'this video' : 'this photo'} onClose={() => setAsking(false)} onDone={how => part(DELETE[how])} />}
              {locking && <VaultPicker ids={[id]} onClose={() => setLocking(false)} onDone={next ?? prev ?? onClose} />}
              {album && <AlbumPicker ids={[id]} onClose={() => setAlbum(false)} />}
            </>
          )}
        </aside>
      </div>
    </Dialog>
  )
}

export const removeLabel = (person: number, faceId: number) => del(`/people/${person}/labels/${faceId}`)
