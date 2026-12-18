import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { bytes, get, length, n, plural, post, save, things, when } from './api'
import { MediaPicker } from './albums'
import type { Job, Lot, VaultCard, VaultItem, VaultState } from './api'
import { Ask, Dialog, Empty, Icon, useAction, useApp, useData } from './components'
import { ICON } from './icons'
import { Working } from './system'

const at = (id: string, what: 'thumb' | 'view' | 'download') => `/api/vault/items/${id}/${what}`
const LEAST = 8

const Lock = () => <span className="tile p6 big" aria-hidden><svg viewBox="0 0 24 24"><path d={ICON.vault} fillRule="evenodd" /></svg></span>

function Password({ label, value, onChange, focus }: { label: string; value: string; onChange: (v: string) => void; focus?: boolean }) {
  return <label className="field">{label}<input type="password" value={value} onChange={e => onChange(e.target.value)} autoFocus={focus} autoComplete="off" maxLength={1000} /></label>
}

/** Ask for the password, or for the recovery code when it is forgotten. */
function Unlock({ onOpen }: { onOpen: () => void }) {
  const [text, setText] = useState('')
  const [code, setCode] = useState<string | null>(null)
  const [wrong, setWrong] = useState('')
  const [busy, setBusy] = useState(false)
  const go = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true)
    try {
      await (code === null ? post('/vault/open', { password: text }) : post('/vault/recover', { code, password: text }))
      onOpen()
    } catch (err) { setWrong((err as Error).message); setText('') } finally { setBusy(false) }
  }
  return (
    <form className="unlock" onSubmit={go}>
      {code !== null && <label className="field">Recovery code<input autoFocus value={code} onChange={e => setCode(e.target.value)} placeholder="ABCD-EFGH-…" spellCheck={false} autoComplete="off" /></label>}
      <Password key={String(code === null)} label={code === null ? 'Password' : 'New password'} value={text} onChange={v => { setText(v); setWrong('') }} focus={code === null} />
      {wrong && <p className="bad" role="alert">{wrong}</p>}
      <div className="row"><button className="primary" disabled={busy || !text || (code !== null && (!code.trim() || text.length < LEAST))}>{busy ? 'Opening…' : code === null ? 'Unlock' : 'Set password and unlock'}</button>
        <button type="button" className="link" onClick={() => { setCode(code === null ? '' : null); setText(''); setWrong('') }}>{code === null ? 'Forgot password?' : 'Use the password'}</button></div>
    </form>
  )
}

function Create({ onCode }: { onCode: (code: string) => void }) {
  const [one, setOne] = useState('')
  const [two, setTwo] = useState('')
  const { busy, run } = useAction()
  return (
    <form className="unlock" onSubmit={e => { e.preventDefault(); run(async () => onCode((await post<{ code: string }>('/vault/create', { password: one })).code)) }}>
      <Password label={`Password (at least ${LEAST} characters)`} value={one} onChange={setOne} focus />
      <Password label="Type it again" value={two} onChange={setTwo} />
      {two && one !== two && <p className="bad">The two passwords are different.</p>}
      <button className="primary" disabled={busy || one.length < LEAST || one !== two}>{busy ? 'Creating…' : 'Create vault'}</button>
    </form>
  )
}

function Code({ code, onDone }: { code: string; onDone: () => void }) {
  const { notify } = useApp()
  const [kept, setKept] = useState(false)
  return (
    <section className="slab"><h2>Write down your recovery code</h2>
      <p>If you forget the password, this code is the only other way in. Without both, nobody can open these photos again. It is shown only once.</p>
      <p className="code">{code}</p>
      <button onClick={() => navigator.clipboard.writeText(code).then(() => notify('Copied.'), () => notify('Copying did not work. Write the code down.', true))}>Copy code</button>
      <label className="optin"><input type="checkbox" checked={kept} onChange={e => setKept(e.target.checked)} />I have saved this code somewhere safe</label>
      <button className="primary" disabled={!kept} onClick={onDone}>Open the vault</button>
    </section>
  )
}

function ChangePassword({ onClose }: { onClose: () => void }) {
  const [old, setOld] = useState('')
  const [one, setOne] = useState('')
  const [two, setTwo] = useState('')
  const { busy, run } = useAction()
  return (
    <Dialog title="Change vault password" onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); run(() => post('/vault/password', { old, password: one }), 'Password changed.').then(ok => ok && onClose()) }}>
        <Password label="Current password" value={old} onChange={setOld} />
        <Password label={`New password (at least ${LEAST} characters)`} value={one} onChange={setOne} />
        <Password label="Type it again" value={two} onChange={setTwo} />
        {two && one !== two && <p className="bad">The two passwords are different.</p>}
        <p>Your recovery code stays the same.</p>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !old || one.length < LEAST || one !== two}>Change password</button></footer>
      </form>
    </Dialog>
  )
}

/** Choose a vault album by name: one that exists, or a new one. */
function AlbumField({ albums, value, onChange }: { albums: { name: string; count: number }[]; value: string; onChange: (v: string) => void }) {
  return <>
    <label className="field">Album name<input type="text" autoFocus value={value} onChange={e => onChange(e.target.value)} maxLength={80} placeholder="Private" /></label>
    {albums.length > 0 && <div className="ideas">{albums.map(a => <button type="button" key={a.name} className="chip" aria-pressed={a.name === value} onClick={() => onChange(a.name)}>{a.name}</button>)}</div>}
  </>
}

/** Move library photos into the vault. `suggest` fills in the album name, and what is inside comes above the choices.
    With `person`, their card in People moves as well, and the photos go onto it. */
export function VaultPicker({ ids, videos = 0, suggest = '', person, children, onClose, onDone }: {
  ids: number[]; videos?: number; suggest?: string; person?: number; children?: ReactNode; onClose: () => void; onDone?: () => void
}) {
  const { go, refresh } = useApp()
  const { data, reload } = useData<VaultState>('/vault')
  const { busy, run } = useAction()
  const [album, setAlbum] = useState(suggest)
  const [near, setNear] = useState<{ same: number; versions: number } | null>(null)
  const [copies, setCopies] = useState(true)
  const [versions, setVersions] = useState(false)
  useEffect(() => {
    if (!data?.open) return
    if (!ids.length) { setNear({ same: 0, versions: 0 }); return }
    let live = true
    setNear(null)
    post<typeof near>('/vault/around', { ids }).then(x => live && setNear(x), () => live && setNear({ same: 0, versions: 0 }))
    return () => { live = false }
  }, [data?.open, ids.length])
  const these = things(ids.length, videos)
  return (
    <Dialog title={person ? `Move ${suggest} to the vault` : children ? 'Move all to the vault' : `Move ${these} to the vault`} onClose={onClose}>
      {!data ? <p className="quiet">Loading…</p>
        : !data.exists ? <><p>Create the vault first. You choose a password for it, then you can move photos in.</p>
          <footer><button onClick={onClose}>Cancel</button><button className="primary" onClick={() => { onClose(); go('/vault') }}>Create the vault</button></footer></>
        : !data.open ? <Unlock onOpen={() => { reload(); refresh() }} />
        : <form onSubmit={e => { e.preventDefault(); run(() => post('/vault/add', { ids, album: person ? suggest : album.trim(), copies, versions, person })).then(ok => { if (ok) { onClose(); onDone?.() } }) }}>
          {children}
          {!person && <AlbumField albums={data.albums ?? []} value={album} onChange={setAlbum} />}
          <p>The files are encrypted, checked, and then erased from their folders. They also leave search, people and albums.</p>
          {!!near?.same && <label className="optin"><input type="checkbox" checked={copies} onChange={e => setCopies(e.target.checked)} />
            <span>Also erase {plural(near.same, 'identical copy', 'identical copies')} in other folders. The vault keeps one.</span></label>}
          {!!near?.versions && <label className="optin"><input type="checkbox" checked={versions} onChange={e => setVersions(e.target.checked)} />
            <span>Also move {plural(near.versions, 'other version')} of {ids.length === 1 ? 'this photo' : 'these photos'}, in another size or quality</span></label>}
          <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !(person || album.trim()) || !near}>Move to vault</button></footer>
        </form>}
    </Dialog>
  )
}

/** Everything of one person, place, trip, collection or album. */
export interface Whole { name: string; query: string; kind?: 'person' | 'album' }

function VaultAll({ name, query, kind, onClose }: Whole & { onClose: () => void }) {
  const { go } = useApp()
  const who = kind === 'person' ? Number(new URLSearchParams(query).get('person')) : undefined
  const { data: all, error } = useData<Lot>(`/photos/ids?${query}`)
  const { data: alone } = useData<Lot>(who ? `/photos/ids?${query}&company=alone` : null)
  const { data: doubts } = useData<Lot>(who ? `/photos/ids?person=${who}&state=unsure` : null)
  const [only, setOnly] = useState(false)
  const [card, setCard] = useState(true)
  const [maybe, setMaybe] = useState(false)
  if (!all || (who && !(alone && doubts))) return <Dialog title={`Move ${name} to the vault`} onClose={onClose}><p className={error ? 'bad' : 'quiet'}>{error ?? 'Counting the photos…'}</p></Dialog>
  if (!who && !all.ids.length) return <Dialog title={`Nothing to move for ${name}`} onClose={onClose}><p>There are no photos or videos here.</p><footer><button onClick={onClose}>Close</button></footer></Dialog>
  const lot = only && alone ? alone : all
  const shared = alone ? all.ids.length - alone.ids.length : 0
  const known = new Set(all.ids), extra = (doubts?.ids ?? []).filter(i => !known.has(i))
  const ids = maybe ? [...lot.ids, ...extra] : lot.ids
  const done = () => { if (who && card && location.hash.startsWith(`#/people/${who}`)) go('/people') }
  return (
    <VaultPicker ids={ids} videos={lot.videos} suggest={name} person={card ? who : undefined} onClose={onClose} onDone={done}>
      {all.ids.length > 0 ? <p><b>{things(lot.ids.length, lot.videos)}</b> of {name}, {bytes(lot.bytes)}.{lot.ids.length > 300 && ' This can take a while. You can follow or stop it under Activity.'}</p>
        : <p>No photos of {name} are left in your library, so only the card moves. It joins the vault album “{name}” if there is one.</p>}
      {shared > 0 && <label className="optin"><input type="checkbox" checked={only} disabled={!alone?.ids.length} onChange={e => setOnly(e.target.checked)} />
        <span>Leave out {things(shared, all.videos - alone!.videos)} with other faces in them too</span></label>}
      {extra.length > 0 && <label className="optin"><input type="checkbox" checked={maybe} onChange={e => setMaybe(e.target.checked)} />
        <span>Also move {plural(extra.length, 'photo')} that may show {name}, but {extra.length === 1 ? 'is' : 'are'} not checked yet</span></label>}
      {who && all.ids.length > 0 && <label className="optin"><input type="checkbox" checked={card} onChange={e => setCard(e.target.checked)} />
        <span>Move the card too, so {name} no longer shows in People</span></label>}
      {who && <p className="quiet">{card ? `The name, the reference photos and everything learned are encrypted as well. New photos of ${name} are not recognised until you put the card back.`
        : `${name} stays in People. The reference photos you taught them from stay in their People folder and are not encrypted.`}</p>}
      {kind === 'album' && <p className="quiet">The album stays, and photos you take out of the vault later go back into it.</p>}
    </VaultPicker>
  )
}

/** The way into the vault for a whole lot of photos. It is only there while the vault is open. */
export function HideAll({ corner, ...whole }: Whole & { corner?: boolean }) {
  const { unlocked } = useApp()
  const [asking, setAsking] = useState(false)
  if (!unlocked) return null
  const label = whole.kind === 'person' ? `Move ${whole.name} to the vault` : `Move all of ${whole.name} to the vault`
  return <>
    {corner ? <button className="icon corner" title={label} aria-label={label} onClick={() => setAsking(true)}><Icon name="lock" /></button>
      : <button aria-label={label} onClick={() => setAsking(true)}><Icon name="lock" />{whole.kind === 'person' ? 'Move to vault' : 'Move all to vault'}</button>}
    {asking && <VaultAll {...whole} onClose={() => setAsking(false)} />}
  </>
}

/** Whether the vault is open. It locks itself when nobody uses the app; moving around, or a video that plays, counts as use. */
export function useUnlocked(shown: boolean, tick: number, refresh: () => void) {
  const [open, setOpen] = useState(false)
  const was = useRef(false)
  useEffect(() => {
    if (!shown) { was.current = false; setOpen(false); return }
    let live = true
    const look = () => get<VaultState>('/vault').then(s => {
      if (!live) return
      setOpen(s.open)
      if (s.open !== was.current) { was.current = s.open; refresh() }
    }, () => {})
    look()
    const timer = setInterval(look, 5000)
    return () => { live = false; clearInterval(timer) }
  }, [shown, tick, refresh])
  useEffect(() => {
    if (!open) return
    let used = false
    const mark = () => { used = true }
    const events = ['pointermove', 'keydown', 'wheel', 'touchstart'] as const
    events.forEach(e => addEventListener(e, mark, { passive: true }))
    const tell = setInterval(() => {
      if (used || [...document.querySelectorAll('video')].some(v => !v.paused)) post('/vault/touch').catch(() => {})
      used = false
    }, 30000)
    return () => { events.forEach(e => removeEventListener(e, mark)); clearInterval(tell) }
  }, [open])
  return shown && open
}

const download = async (ids: string[]) =>
  save(ids.length === 1 ? at(ids[0], 'download') : `/api/vault/download/${(await post<{ ticket: string }>('/vault/download', { ids })).ticket}`)

type Asking = 'erase' | 'restore' | 'album' | null

/** The questions that the grid and the open photo share. */
function Questions({ asking, ids, albums, onClose, onDone }: { asking: Asking; ids: string[]; albums: VaultState['albums']; onClose: () => void; onDone: () => void }) {
  const { run, busy } = useAction()
  const [name, setName] = useState('')
  const these = plural(ids.length, 'photo')
  const act = (url: string, more = {}, done?: string) => { onClose(); run(() => post(url, { ids, ...more }), done).then(ok => ok && onDone()) }
  if (asking === 'erase') return <Ask title={`Delete ${these} forever?`} action="Delete forever" danger onClose={onClose} onDone={() => act('/vault/erase')}>
    The vault holds the only copy, so this cannot be undone.</Ask>
  if (asking === 'restore') return <Ask title={`Take ${these} out of the vault?`} action="Take out" onClose={onClose} onDone={() => act('/vault/restore')}>
    They are decrypted and go back to the folders they came from. They show up in your library again.</Ask>
  if (asking === 'album') return <Dialog title={`Move ${these} to another album`} onClose={onClose}>
    <form onSubmit={e => { e.preventDefault(); act('/vault/album', { album: name.trim() }, `Moved ${these} to ${name.trim()}.`) }}>
      <AlbumField albums={albums ?? []} value={name} onChange={setName} />
      <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !name.trim()}>Move</button></footer></form></Dialog>
  return null
}

function VaultViewer({ p, albums, prev, next, onClose }: { p: VaultItem; albums: VaultState['albums']; prev?: () => void; next?: () => void; onClose: () => void }) {
  const { notify } = useApp()
  const [asking, setAsking] = useState<Asking>(null)
  const [bad, setBad] = useState('')
  useEffect(() => setBad(''), [p.id])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (asking || ['INPUT', 'VIDEO'].includes((e.target as HTMLElement).tagName)) return
      if (e.key === 'ArrowLeft') prev?.()
      if (e.key === 'ArrowRight') next?.()
      if (e.key === 'Delete') setAsking('erase')
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  })
  const failed = () => fetch(at(p.id, 'view')).then(async r => setBad(r.ok ? 'Your browser cannot play this format. Download the video to watch it.' : (await r.json()).detail), () => setBad('This cannot be shown.'))
  return (
    <Dialog title={p.name} onClose={onClose} wide>
      <div className="viewer">
        <div className="stage">
          {bad ? <p className="bad">{bad}</p>
            : p.d !== null ? <div className="film"><video key={p.id} src={at(p.id, 'view')} poster={at(p.id, 'thumb')} controls playsInline aria-label={p.name} onError={failed} /></div>
            : <div className="room"><div className="photo" style={{ aspectRatio: `${p.w} / ${p.h}`, '--ratio': p.w / p.h } as React.CSSProperties}><img src={at(p.id, 'view')} alt={p.name} onError={failed} /></div></div>}
          <button className="turn left" onClick={prev} disabled={!prev} aria-label="Previous photo">‹</button>
          <button className="turn right" onClick={next} disabled={!next} aria-label="Next photo">›</button>
        </div>
        <aside>
          <div className="row">
            <button onClick={() => download([p.id]).catch(e => notify(e.message, true))}><Icon name="down" />Download</button>
            <button onClick={() => setAsking('restore')}>Take out of vault</button>
            <button onClick={() => setAsking('album')}>Change album</button>
            <button onClick={() => setAsking('erase')}><Icon name="trash" />Delete</button>
          </div>
          <dl><dt>Album</dt><dd>{p.album}</dd><dt>Taken</dt><dd>{p.t ? when(p.t) : 'Not known'}</dd>{p.d !== null && <><dt>Length</dt><dd>{length(p.d)}</dd></>}
            <dt>Size</dt><dd>{n(p.w)} × {n(p.h)}, {bytes(p.size)}</dd>
            {p.more > 0 && <><dt>Kept with it</dt><dd>{plural(p.more, 'more file')}, such as a RAW version or edits</dd></>}
            <dt>Came from</dt><dd className="path">{p.path}</dd></dl>
        </aside>
      </div>
      <Questions asking={asking} ids={[p.id]} albums={albums} onClose={() => setAsking(null)} onDone={asking === 'album' ? () => {} : onClose} />
    </Dialog>
  )
}

const STEP = 200

const WORK = ['vault', 'unvault', 'vault-erase']
const tint = (name: string) => [...name].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 997, 7) % 8

/** The cards: people who are hidden, and albums. */
function VaultCards({ state, jobs, onOpen }: { state: VaultState; jobs: Job[]; onOpen: (name: string | null) => void }) {
  const [making, setMaking] = useState(false)
  const albums = state.albums ?? [], people = albums.filter(a => a.person), rest = albums.filter(a => !a.person)
  const open = (name: string | null) => (e: React.MouseEvent) => { e.preventDefault(); onOpen(name) }
  return (
    <>
      <Working jobs={jobs} kinds={WORK} />
      {people.length > 0 && <section><h2>People</h2><ul className="people">{people.map(a => (
        <li key={a.name}><a className={`p${tint(a.name)}`} href="#/vault" onClick={open(a.name)}>
          <span className="avatar"><Face a={a} /></span>
          <strong>{a.name}</strong><span>{a.count ? things(a.count, a.videos) : 'No photos yet'}</span></a></li>))}</ul></section>}
      <section>
        <div className="head"><h2>Albums</h2><button className="primary" onClick={() => setMaking(true)}><Icon name="plus" />New album</button></div>
        {!rest.length && !state.total ? <p className="quiet">Make an album and choose what goes in from anywhere in your library. Or select photos on any page and click Move to vault. The lock on a card under People, Places or Collections moves all of it.</p>
          : <ul className="mosaics">
            {state.total! > 0 && <li><a className="p0" href="#/vault" onClick={open(null)}><span className="mosaic of0"><Icon name="lock" /></span><strong>Everything</strong><span>{plural(state.total!, 'item')}, {bytes(state.bytes!)}</span></a></li>}
            {rest.map(a => <li key={a.name}><a className={`p${tint(a.name)}`} href="#/vault" onClick={open(a.name)}>
              <span className={`mosaic of${a.covers.length}`}>{a.covers.map(c => <img key={c} src={at(c, 'thumb')} alt="" loading="lazy" />)}{!a.covers.length && <Icon name="album" />}</span>
              <strong>{a.name}</strong><span>{a.count ? things(a.count, a.videos) : 'Empty'}</span></a></li>)}</ul>}
      </section>
      {making && <NewVaultAlbum onClose={() => setMaking(false)} onMade={name => { setMaking(false); onOpen(name) }} />}
    </>
  )
}

function Face({ a }: { a: VaultCard }) {
  const [none, setNone] = useState(false)
  if (none || !a.card) return a.covers[0] ? <img src={at(a.covers[0], 'thumb')} alt="" /> : <span className="avatar-blank">{a.name.slice(0, 1).toUpperCase()}</span>
  return <img src={`/api/vault/cards/${a.card}/face`} alt="" onError={() => setNone(true)} />
}

function NewVaultAlbum({ onClose, onMade }: { onClose: () => void; onMade: (name: string) => void }) {
  const { busy, run } = useAction()
  const [name, setName] = useState('')
  const make = () => run(async () => { onMade((await post<{ name: string }>('/vault/cards', { name: name.trim() })).name) })
  return (
    <Dialog title="New vault album" onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); make() }}>
        <label className="field">Album name<input type="text" autoFocus value={name} onChange={e => setName(e.target.value)} maxLength={80} autoComplete="off" placeholder="Private" /></label>
        <p>The name is encrypted, too. Next, choose photos and videos for it.</p>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !name.trim()}>Create album</button></footer>
      </form>
    </Dialog>
  )
}

/** Choose from the whole library, then confirm the move. */
function Fill({ name, onClose }: { name: string; onClose: () => void }) {
  const [ids, setIds] = useState<number[] | null>(null)
  if (ids) return <VaultPicker ids={ids} suggest={name} onClose={onClose} />
  return <MediaPicker album={{ id: 0, name, kind: 'all' }} onClose={onClose} onPick={setIds} />
}

function Inside({ state, jobs }: { state: VaultState; jobs: Job[] }) {
  const [view, setView] = useState<{ name: string | null } | null>(null)
  const shown = useRef<string | null | undefined>(undefined)       // the card on screen now
  const here = !!view && (view.name === null ? !!state.total : (state.albums ?? []).some(a => a.name === view.name))
  // A card that was just made or renamed opens as soon as the list has it. One that was open and is gone leads back to the list.
  useEffect(() => {
    if (view && here) shown.current = view.name
    else if (view && shown.current === view.name) { shown.current = undefined; setView(null) }
  }, [view, here])
  const open = (name: string | null) => { shown.current = undefined; setView({ name }) }
  useEffect(() => { scrollTo(0, 0) }, [view?.name, here])
  if (!view || !here) return <VaultCards state={state} jobs={jobs} onOpen={open} />
  return <VaultAlbum key={String(view.name)} state={state} jobs={jobs} album={view.name} onBack={() => setView(null)} onRenamed={open} />
}

function VaultAlbum({ state, jobs, album, onBack, onRenamed }: { state: VaultState; jobs: Job[]; album: string | null; onBack: () => void; onRenamed: (name: string) => void }) {
  const { notify, refresh } = useApp()
  const { run, busy } = useAction()
  const { data: items } = useData<VaultItem[]>(`/vault/items${album === null ? '' : `?album=${encodeURIComponent(album)}`}`)
  const [chosen, setChosen] = useState<ReadonlySet<string>>(new Set())
  const [selecting, setSelecting] = useState(false)
  const [shown, setShown] = useState(STEP)
  const [seen, setSeen] = useState<string | null>(null)
  const [asking, setAsking] = useState<Asking>(null)
  const [dialog, setDialog] = useState<'name' | 'fill' | 'out' | 'remove' | null>(null)
  const last = useRef<string | null>(null)
  const albums = state.albums ?? []
  const card = albums.find(a => a.name === album)
  const leave = useCallback(() => { setChosen(new Set()); setSelecting(false) }, [])
  useEffect(() => { if (items) setChosen(c => (c.size ? new Set([...c].filter(x => items.some(i => i.id === x))) : c)) }, [items])
  const list = items ?? []
  const choosing = selecting || chosen.size > 0
  const pick = (id: string, range: boolean) => {
    const ids = list.map(p => p.id), from = last.current ? ids.indexOf(last.current) : -1, to = ids.indexOf(id)
    last.current = id
    setChosen(old => {
      const next = new Set(old)
      if (range && from >= 0) ids.slice(Math.min(from, to), Math.max(from, to) + 1).forEach(x => next.add(x))
      else if (!next.delete(id)) next.add(id)
      return next
    })
  }
  const i = list.findIndex(p => p.id === seen)
  return (
    <>
      <button className="back" onClick={onBack}><span aria-hidden>‹</span> All cards</button>
      <header className="head">
        <div><h2 className="big-title">{album ?? 'Everything'}</h2><p className="quiet">{card ? things(card.count, card.videos) : plural(state.total!, 'item')}</p></div>
        {card && <div className="actions">
          <button className="primary" onClick={() => setDialog('fill')}><Icon name="plus" />Add photos</button>
          <button onClick={() => setDialog('name')}>Rename</button>
          {card.person ? <button disabled={busy} onClick={() => setDialog('out')}>Put back in People</button>
            : card.count > 0 ? <button disabled={busy} onClick={() => setDialog('out')}>Take all out</button>
            : <button disabled={busy} onClick={() => setDialog('remove')}>Delete album</button>}
        </div>}
      </header>
      <Working jobs={jobs} kinds={WORK} />
      {items && !list.length && <Empty title={`No photos in ${album} yet`} action={<button className="primary" onClick={() => setDialog('fill')}>Choose photos and videos</button>}>
        Pick them from anywhere in your library. You can also select photos on any page, click Move to vault and choose this card.</Empty>}
      {list.length > 0 && <div className="selecting"><button aria-pressed={choosing} onClick={() => (choosing ? leave() : setSelecting(true))}><Icon name="tick" />{choosing ? 'Stop selecting' : 'Select photos'}</button></div>}
      <div className="sheet">{list.slice(0, shown).map(p => {
        const ratio = p.w && p.h ? Math.min(Math.max(p.w / p.h, 0.5), 2.6) : 1.4
        return (
          <div key={p.id} className={`frame${chosen.has(p.id) ? ' chosen' : ''}${choosing ? ' choosing' : ''}`} style={{ flexGrow: ratio, flexBasis: `calc(${ratio} * var(--row, 11rem))`, aspectRatio: ratio }}>
            <button className="see" title={p.name} aria-label={choosing ? `Select ${p.name}` : p.name} aria-pressed={choosing ? chosen.has(p.id) : undefined}
              onClick={e => (choosing || e.shiftKey || e.ctrlKey || e.metaKey ? pick(p.id, e.shiftKey) : setSeen(p.id))}>
              <img src={at(p.id, 'thumb')} loading="lazy" decoding="async" alt="" />{p.d !== null && <span className="long"><Icon name="play" />{length(p.d)}</span>}</button>
            <button className="pick" aria-label={`Select ${p.name}`} aria-pressed={chosen.has(p.id)} onClick={e => pick(p.id, e.shiftKey)}><Icon name="tick" /></button>
          </div>)
      })}<span className="filler" /></div>
      {list.length > shown && <button className="more" onClick={() => setShown(s => s + STEP)}>Show more photos</button>}
      {choosing && <div className="chosen" role="toolbar" aria-label="Selected photos">
        <strong aria-live="polite">{chosen.size ? plural(chosen.size, 'photo') : 'Click photos to select them'}</strong>
        {chosen.size > 0 && <>
          <button onClick={() => download([...chosen]).catch(e => notify(e.message, true))}><Icon name="down" />Download</button>
          <button onClick={() => setAsking('restore')}>Take out of vault</button>
          <button onClick={() => setAsking('album')}>Change album</button>
          <button className="del" onClick={() => setAsking('erase')}><Icon name="trash" />Delete</button></>}
        {chosen.size < list.length && <button onClick={() => setChosen(new Set(list.map(p => p.id)))}>Select all</button>}
        <button className="icon" onClick={leave} aria-label="Stop selecting">✕</button>
        <Questions asking={asking} ids={[...chosen]} albums={albums} onClose={() => setAsking(null)} onDone={() => { leave(); refresh() }} />
      </div>}
      {i >= 0 && <VaultViewer p={list[i]} albums={albums} onClose={() => setSeen(null)} prev={i > 0 ? () => setSeen(list[i - 1].id) : undefined} next={list[i + 1] && (() => setSeen(list[i + 1].id))} />}
      {dialog === 'fill' && <Fill name={album!} onClose={() => setDialog(null)} />}
      {dialog === 'name' && <Ask title={card?.person ? 'Rename person' : 'Rename album'} action="Rename" initial={album!} onClose={() => setDialog(null)}
        onDone={name => run(() => post('/vault/rename', { old: album, new: name })).then(ok => ok && onRenamed(name.trim().replace(/\s+/g, ' ')))}>
        {albums.length > 1 ? 'Give it the name of another card to join the two.' : undefined}</Ask>}
      {dialog === 'out' && card && <Ask title={card.person ? `Put ${album} back in People?` : `Take everything out of ${album}?`} action={card.person ? 'Put back' : 'Take out'} onClose={() => setDialog(null)}
        onDone={() => { setDialog(null); run(() => post('/vault/cards/restore', { name: album })) }}>
        {card.count > 0 && `${things(card.count, card.videos).replace(/^./, c => c.toUpperCase())} ${card.count === 1 ? 'is' : 'are'} decrypted and go back to the folders they came from. `}
        {card.person ? 'The card, the reference photos and everything learned go back to People.' : 'The empty card is removed.'}</Ask>}
      {dialog === 'remove' && <Ask title={`Delete ${album}?`} action="Delete album" onClose={() => setDialog(null)}
        onDone={() => { setDialog(null); run(() => post('/vault/cards/delete', { name: album })) }}>It is empty, so no photos are lost.</Ask>}
    </>
  )
}

const Gate = ({ title, children, form }: { title: string; children: ReactNode; form: ReactNode }) => (
  <section className="empty gate"><Lock /><div><h2>{title}</h2><p>{children}</p>{form}</div></section>)

export function VaultView({ jobs }: { jobs: Job[] }) {
  const { refresh, hideVault } = useApp()
  const { data } = useData<VaultState>('/vault')
  const [code, setCode] = useState<string | null>(null)
  const [changing, setChanging] = useState(false)
  const open = !!data?.open
  if (!data) return <p className="quiet pad">Loading…</p>
  return (
    <>
      <header className="head"><h1>Vault</h1>
        {open && !code && <div className="actions"><button onClick={() => setChanging(true)}>Change password</button><button className="primary" onClick={hideVault}>Lock and hide</button></div>}</header>
      {code ? <Code code={code} onDone={() => { setCode(null); refresh() }} />
        : !data.exists ? <Gate title="Create your vault" form={<Create onCode={setCode} />}>Photos you move here are encrypted on this computer. Nobody can see them, or their names, without your password.</Gate>
        : !open ? <Gate title="The vault is locked" form={<Unlock onOpen={refresh} />}>Enter your password to see what is inside. It locks itself after 5 minutes without use.</Gate>
        : <Inside state={data} jobs={jobs} />}
      {changing && open && <ChangePassword onClose={() => setChanging(false)} />}
    </>
  )
}
export const lockNow = () => fetch('/api/vault/lock', { method: 'POST', headers: { 'X-VisageFolio': '1' }, keepalive: true }).catch(() => {})
