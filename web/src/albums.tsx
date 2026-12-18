import { useCallback, useEffect, useRef, useState } from 'react'
import { get, length, n, post, things, thumb } from './api'
import type { AlbumKind, Facets, Found, Lot, PhotoItem } from './api'
import { Dialog, Icon, Pick, useAction, useApp, useData } from './components'

const KINDS: [AlbumKind, string, string][] = [
  ['photo', 'Photo album', 'Holds photos only.'],
  ['video', 'Video album', 'Holds videos only.'],
  ['all', 'Mixed album', 'Holds photos and videos together.'],
]
/** What is chosen for an album of this kind. */
export const holds = (kind: AlbumKind) => ({ photo: 'photos', video: 'videos', all: 'photos and videos' })[kind]

/** Name an album, say what it is for, then choose what goes in. */
export function NewAlbum({ kind: first = 'photo', onClose }: { kind?: AlbumKind; onClose: () => void }) {
  const { go } = useApp()
  const { busy, run } = useAction()
  const [name, setName] = useState('')
  const [kind, setKind] = useState(first)
  const [made, setMade] = useState<{ id: number; name: string; kind: AlbumKind } | null>(null)
  if (made) return <MediaPicker album={made} onClose={() => { onClose(); go(`/library?album=${made.id}`) }} />
  const create = () => run(async () => {
    const a = await post<{ id: number }>('/albums', { name: name.trim(), kind })
    setMade({ id: a.id, name: name.trim(), kind })
  })
  return (
    <Dialog title="New album" onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); create() }}>
        <label className="field">Album name<input autoFocus value={name} onChange={e => setName(e.target.value)} maxLength={80} placeholder="Goa trip" /></label>
        <div className="ways">{KINDS.map(([v, title, text]) => (
          <label key={v} className="way"><input type="radio" name="kind" checked={kind === v} onChange={() => setKind(v)} />
            <span><strong>{title}</strong><span>{text}</span></span></label>))}</div>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !name.trim()}>Choose {holds(kind)}</button></footer>
      </form>
    </Dialog>
  )
}

const PAGE = 120

/** Look through the library and mark what goes into an album. Marks stay while the search and filters change. */
export function MediaPicker({ album, onClose, onPick }: {
  album: { id: number; name: string; kind: AlbumKind }; onClose: () => void
  onPick?: (ids: number[]) => void                         // what to do with them, when this is not an album of the library
}) {
  const { people, notify } = useApp()
  const { busy, run } = useAction()
  const { data: facets } = useData<Facets>('/facets')
  const { data: inside } = useData<Lot>(onPick ? null : `/photos/ids?album=${album.id}`)
  const [text, setText] = useState('')
  const [q, setQ] = useState('')
  const [person, setPerson] = useState('')
  const [year, setYear] = useState('')
  const [tag, setTag] = useState('')
  const [place, setPlace] = useState('')
  const [media, setMedia] = useState<string>(album.kind === 'all' ? '' : album.kind)
  const [found, setFound] = useState<{ query: string; items: PhotoItem[]; total: number } | null>(null)
  const [chosen, setChosen] = useState<ReadonlySet<number>>(new Set())
  const box = useRef<HTMLDivElement>(null)
  const end = useRef<HTMLDivElement>(null)
  const loading = useRef(false)
  const last = useRef<number | null>(null)
  const query = new URLSearchParams(Object.entries({ q, person, year, tag, place, media }).filter(([, v]) => v)).toString()
  useEffect(() => { const t = setTimeout(() => setQ(text.trim()), 350); return () => clearTimeout(t) }, [text])
  useEffect(() => {
    let live = true
    box.current?.scrollTo(0, 0)
    last.current = null
    get<Found>(`/photos?${query}&limit=${PAGE}`).then(d => live && setFound({ query, items: d.items, total: d.total }), e => live && notify(e.message, true))
    return () => { live = false }
  }, [query, notify])
  useEffect(() => {
    if (!end.current || !found || found.items.length >= found.total) return
    const io = new IntersectionObserver(async ([e]) => {
      if (!e.isIntersecting || loading.current) return
      loading.current = true
      try {
        const d = await get<Found>(`/photos?${found.query}&limit=${PAGE}&offset=${found.items.length}`)
        setFound(old => {
          if (old?.query !== found.query) return old
          const seen = new Set(old.items.map(x => x.id)), items = [...old.items, ...d.items.filter(x => !seen.has(x.id))]
          return { ...old, items, total: d.items.length ? d.total : items.length }
        })
      } catch (err) { notify((err as Error).message, true) } finally { loading.current = false }
    }, { root: box.current, rootMargin: '900px' })
    io.observe(end.current)
    return () => io.disconnect()
  }, [found, notify])
  const here = new Set(inside?.ids)
  const items = found?.items.filter(p => !p.error) ?? []
  const pick = useCallback((id: number, range: boolean, ids: number[]) => {
    const from = last.current === null ? -1 : ids.indexOf(last.current), to = ids.indexOf(id)
    last.current = id
    setChosen(old => {
      const next = new Set(old)
      if (range && from >= 0) ids.slice(Math.min(from, to), Math.max(from, to) + 1).forEach(x => next.add(x))
      else if (!next.delete(id)) next.add(id)
      return next
    })
  }, [])
  const free = items.filter(p => !here.has(p.id)).map(p => p.id)
  // "Everything" is only offered for exact filters. A search in words also returns loose matches.
  const narrow = !q && (person || year || tag || place) && found && found.total > 0
  const everything = () => run(async () => {
    const all = await get<Lot>(`/photos/ids?${query}`)
    setChosen(old => new Set([...old, ...all.ids.filter(x => !here.has(x))]))
  })
  const add = () => onPick ? onPick([...chosen]) : run(() => post(`/albums/${album.id}/add`, { ids: [...chosen] }), `Added ${n(chosen.size)} to ${album.name}.`).then(ok => ok && onClose())
  return (
    <Dialog title={`Add ${holds(album.kind)} to ${album.name}`} onClose={onClose}>
      <div className="picker">
        <div className="picker-filters">
          <label className="find"><Icon name="search" /><input type="text" aria-label={`Search ${holds(album.kind)}`} value={text} onChange={e => setText(e.target.value)} maxLength={300}
            placeholder="Describe it, name a person or a place" /></label>
          <div className="picks">
            <Pick label="Person" value={person} onChange={setPerson} options={[['', 'Anyone'], ...people.filter(p => p.matched).map(p => [String(p.id), p.name] as [string, string])]} />
            <Pick label="Year" value={year} onChange={setYear} options={[['', 'Any year'], ...(facets?.years ?? []).map(y => [String(y.year), String(y.year)] as [string, string])]} />
            {!!facets?.tags.length && <Pick label="Collection" value={tag} onChange={setTag} options={[['', 'Any collection'], ...facets.tags.map(t => [t.name, t.name] as [string, string])]} />}
            {!!facets?.places.length && <Pick label="Place" value={place} onChange={setPlace} options={[['', 'Any place'], ...facets.places.slice(0, 80).map(x => [x.key, x.name] as [string, string])]} />}
            {album.kind === 'all' && <Pick label="Kind" value={media} onChange={setMedia} options={[['', 'Photos and videos'], ['photo', 'Photos only'], ['video', 'Videos only']]} />}
            {narrow && <button disabled={busy} onClick={everything}>Select all {n(found.total)}</button>}
          </div>
        </div>
        <div className="picker-box" ref={box} aria-busy={found?.query !== query}>
          {!found ? <p className="quiet pad">Loading…</p> : !found.total ? <p className="quiet pad">Nothing matches. Try fewer filters or other words.</p>
            : <ul className="cells">{items.map(p => {
              const has = here.has(p.id), on = chosen.has(p.id)
              return <li key={p.id}><button className={on ? 'cell on' : 'cell'} disabled={has} aria-pressed={on || has} aria-label={has ? `${p.name}, already in the album` : p.name} title={p.name}
                onClick={e => pick(p.id, e.shiftKey, free)}>
                <img src={thumb(p.id)} alt="" loading="lazy" decoding="async" />
                {has ? <b>In album</b> : <i aria-hidden><Icon name="tick" /></i>}
                {p.d !== null && <span className="long"><Icon name="play" />{length(p.d)}</span>}</button></li>
            })}</ul>}
          <div ref={end} />
        </div>
        <footer>
          <p aria-live="polite">{chosen.size ? <><b>{n(chosen.size)} selected</b> <button className="link" onClick={() => setChosen(new Set())}>Clear</button></>
            : <span className="quiet">{found ? `${things(found.total, media === 'video' ? found.total : 0)}. Click to select, Shift-click for a range.` : ''}</span>}</p>
          <button onClick={onClose}>{chosen.size ? 'Cancel' : 'Close'}</button>
          <button className="primary" disabled={busy || !chosen.size} onClick={add}>{onPick ? 'Continue' : 'Add to album'}</button>
        </footer>
      </div>
    </Dialog>
  )
}
