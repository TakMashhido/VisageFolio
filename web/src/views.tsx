import { useEffect, useRef, useState, type ReactNode } from 'react'
import { bytes, del, face, full, get, isPhoto, n, patch, plural, post, uploadReferences, when } from './api'
import type { Batch, Card, Group, Layout, Job, Person, PersonDetail, PhotoDetail, Preview, Settings, Status } from './api'
import {
  Ask, Avatar, Dialog, DropZone, Empty, FolderPicker, hue, Icon, PhotoGrid, removeLabel, useAction, useApp, useData,
} from './components'
import { Story } from './explore'
import { Working } from './system'
import { HideAll } from './vault'

const pct = (x: number) => (x >= 0.9995 ? '100%' : `${(x * 100).toFixed(x >= 0.99 ? 1 : 0)}%`)

// --- people ---------------------------------------------------------------------------------------

const sameFile = (a: File, b: File) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified

function StagedPhoto({ file, onRemove, disabled }: { file: File; onRemove: () => void; disabled: boolean }) {
  const [url, setUrl] = useState('')
  const [plain, setPlain] = useState(false)
  useEffect(() => {
    const u = URL.createObjectURL(file)
    setUrl(u)
    return () => URL.revokeObjectURL(u)
  }, [file])
  return (
    <li>
      {plain ? <span className="no-preview">{file.name}</span> : url && <img src={url} alt={file.name} title={file.name} onError={() => setPlain(true)} />}
      <button type="button" className="icon" onClick={onRemove} disabled={disabled} aria-label={`Remove ${file.name}`}>✕</button>
    </li>
  )
}

/** Collect as many photos as you like, look them over, then train. Nothing is learned before that click. */
function useStaged() {
  const { notify } = useApp()
  const [files, setFiles] = useState<File[]>([])
  const [sent, setSent] = useState<number | null>(null)
  const add = (picked: File[]) => {
    const photos = picked.filter(isPhoto)
    if (picked.length && photos.length < picked.length)
      notify(`${plural(picked.length - photos.length, 'file')} skipped: not a photo VisageFolio can read.`, true)
    setFiles(old => photos.reduce((all, f) => (all.some(x => sameFile(x, f)) ? all : [...all, f]), old))
  }
  /** Stored photos leave the list as they go, so trying again after a failure never uploads one twice. */
  const upload = async (person: number) => {
    setSent(0)
    try {
      await uploadReferences(person, files, (stored, done) => { setFiles(old => old.filter(f => !stored.includes(f))); setSent(done) })
    } finally { setSent(null) }
  }
  const remove = (f: File) => setFiles(old => old.filter(x => x !== f))
  return { files, sent, add, upload, remove }
}

function Staged({ s, name, compact }: { s: ReturnType<typeof useStaged>; name: string; compact?: boolean }) {
  return (
    <>
      <DropZone onFiles={s.add} compact={compact || s.files.length > 0}>
        <strong>{s.files.length ? 'Add more photos' : `Add photos of ${name || 'this person'}`}</strong>
        <span>{s.files.length ? 'Choose again or drop more. They are added to the ones below.' : 'Click to choose several at once, or drop photos or a whole folder here. Ten or more varied photos work best.'}</span>
      </DropZone>
      {s.files.length > 0 && <ul className="staged" aria-label="Photos to train with">
        {s.files.map(f => <StagedPhoto key={`${f.name}-${f.size}-${f.lastModified}`} file={f} disabled={s.sent !== null} onRemove={() => s.remove(f)} />)}</ul>}
      {s.sent !== null && <progress value={s.sent} aria-label="Adding photos" />}
    </>
  )
}

function NewPerson({ onClose }: { onClose: () => void }) {
  const { go, refresh, notify } = useApp()
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const s = useStaged()
  const save = async (train: boolean) => {
    setBusy(true)
    try {
      const p = await post<Person>('/people', { name })
      await s.upload(p.id)
      if (train) await post(`/people/${p.id}/train`)
      refresh()
      onClose()
      go(`/people/${p.id}`)
    } catch (e) {
      notify((e as Error).message, true)
      setBusy(false)
    }
  }
  return (
    <Dialog title="Add a person" onClose={onClose} wide>
      <form onSubmit={e => { e.preventDefault(); if (s.files.length) save(true) }}>
        <label className="field">Name<input autoFocus value={name} onChange={e => setName(e.target.value)} maxLength={80} /></label>
        <Staged s={s} name={name.trim()} />
        <footer>
          <button type="button" disabled={!name.trim() || busy} onClick={() => save(false)}>Save without training</button>
          <button className="primary" disabled={!name.trim() || busy || !s.files.length}>
            {s.files.length ? `Train with ${plural(s.files.length, 'photo')}` : 'Train'}</button></footer>
      </form>
    </Dialog>
  )
}

function UnknownGroup({ g }: { g: Group }) {
  const { go } = useApp()
  const { run, busy } = useAction()
  const [name, setName] = useState('')
  const save = () => run(async () => {
    const r = await post<{ person: Person }>(`/groups/${g.id}/name`, { name })
    go(`/people/${r.person.id}`)
  })
  return (
    <li className="group">
      <div className="strip">{g.faces.map(f => <img key={f} src={face(f)} alt="" loading="lazy" />)}</div>
      <form onSubmit={e => { e.preventDefault(); save() }}>
        <input aria-label={`Name for this person, seen in ${g.photos} photos`} list="names" value={name}
          onChange={e => setName(e.target.value)} placeholder={`Name (${plural(g.photos, 'photo')})`} />
        <button disabled={busy || !name.trim()}>Save</button>
      </form>
    </li>
  )
}

function Pin({ p, corner }: { p: Person; corner?: boolean }) {
  const { run, busy } = useAction()
  const label = p.pinned ? `Unpin ${p.name}` : `Pin ${p.name} to the top`
  const flip = () => run(() => patch(`/people/${p.id}`, { pinned: !p.pinned }))
  return corner ? <button className="icon corner pin-it" title={label} aria-label={label} aria-pressed={p.pinned} disabled={busy} onClick={flip}><Icon name="pin" /></button>
    : <button aria-label={label} aria-pressed={p.pinned} disabled={busy} onClick={flip}><Icon name="pin" />{p.pinned ? 'Unpin' : 'Pin'}</button>
}

function PersonCard({ p }: { p: Person }) {
  return (
    <li><a className={hue(p.id)} href={`#/people/${p.id}`}>
      <Avatar person={p.id} id={p.cover} name={p.name} />
      <strong>{p.name}</strong>
      <span>{p.model ? plural(p.matched, 'photo') + ' found' : p.waiting ? plural(p.waiting, 'photo') + ' ready to train' : 'Needs photos to learn from'}</span>
      {p.unsure > 0 && <span className="ask">{n(p.unsure)} to check</span>}
    </a>
      <Pin p={p} corner />
      <HideAll corner name={p.name} query={`person=${p.id}&state=match`} kind="person" />
    </li>
  )
}

export function PeopleView({ status, jobs }: { status: Status | null; jobs: Job[] }) {
  const { people } = useApp()
  const { data: groups } = useData<Group[]>('/groups')
  const [adding, setAdding] = useState(false)
  const { run, busy } = useAction()
  const training = jobs.filter(j => j.kind === 'train').map(j => Number(j.key))
  const waiting = people.filter(p => p.waiting > 0 && !training.includes(p.id))
  const pinned = people.filter(p => p.pinned), others = people.filter(p => !p.pinned)
  const openFolder = () => run(() => post('/open', { path: status!.people_dir }))
  return (
    <>
      <header className="head">
        <h1>People</h1>
        <div className="actions">
          <button onClick={openFolder} disabled={!status}>Open People folder</button>
          <button className="primary" onClick={() => setAdding(true)} disabled={!status?.ready}>Add a person</button></div>
      </header>
      {waiting.length > 0 && <section className="slab" aria-label="New photos to train with">
        <h2>New photos in your People folder</h2>
        <ul className="waiting">{waiting.map(p => <li key={p.id}><Avatar person={p.id} id={p.cover} name={p.name} /><b>{p.name}</b><span>{plural(p.waiting, 'new photo')}</span>
          <button className="primary" disabled={busy || !status?.ready} onClick={() => run(() => post(`/people/${p.id}/train`))}>Train</button></li>)}</ul>
        {waiting.length > 1 && <button disabled={busy || !status?.ready} onClick={() => run(() => post('/train', {}))}>Train all {n(waiting.length)} people</button>}
      </section>}
      {people.length ? (
        <>
          {pinned.length > 0 && <section><h2>Pinned</h2><ul className="people">{pinned.map(p => <PersonCard key={p.id} p={p} />)}</ul></section>}
          {others.length > 0 && <section>{pinned.length > 0 && <h2>Everyone else</h2>}<ul className="people">{others.map(p => <PersonCard key={p.id} p={p} />)}</ul></section>}
        </>
      ) : status && (
        <Empty title="Who are you looking for?"
          action={<button className="primary" onClick={() => setAdding(true)} disabled={!status.ready}>Add a person</button>}>
          Give VisageFolio a name and some photos of that person. It learns the face, finds it across your library, and
          can then move every match into one folder. You can also make a folder with their name in{' '}
          <span className="path">{status.people_dir}</span>, put photos in it, and come back here to train.
        </Empty>
      )}
      {!!groups?.length && <section>
        <h2>Faces without a name</h2>
        <p className="quiet">These people appear often in your library. Name one to start finding them.</p>
        <datalist id="names">{people.map(p => <option key={p.id} value={p.name} />)}</datalist>
        <ul className="groups">{groups.map(g => <UnknownGroup key={g.id} g={g} />)}</ul>
      </section>}
      {adding && <NewPerson onClose={() => setAdding(false)} />}
    </>
  )
}

// --- one person -----------------------------------------------------------------------------------

type Tab = 'photos' | 'story' | 'check' | 'model'

export function PersonView({ id, jobs }: { id: number; jobs: Job[] }) {
  const { go } = useApp()
  const { data: p, error } = useData<PersonDetail>(`/people/${id}`)
  const [tab, setTab] = useState<Tab>('photos')
  const [asking, setAsking] = useState<'rename' | 'forget' | null>(null)
  const [open, setOpen] = useState<number | null>(null)       // questions still open, counted down as you answer
  const { run } = useAction()
  const training = jobs.some(j => j.kind === 'train' && j.key === String(id))
  if (error && !p) return <Empty title="This person is no longer here" action={<a href="#/people">Back to people</a>} />
  if (!p) return <p className="quiet pad">Loading…</p>
  const doubts = tab === 'check' && open !== null ? open : p.unsure
  const rename = (name: string) => { if (name !== p.name) run(() => patch(`/people/${id}`, { name })) }
  const remove = () => run(async () => { await del(`/people/${id}`); go('/people') })
  return (
    <>
      {asking === 'rename' && <Ask title={`Rename ${p.name}`} action="Save name" initial={p.name} onDone={rename} onClose={() => setAsking(null)} />}
      {asking === 'forget' && <Ask title={`Forget ${p.name}?`} action={`Forget ${p.name}`} danger onDone={remove} onClose={() => setAsking(null)}>
        What was learned is deleted. Your library is not touched, and the reference photos are kept in “Removed people”.</Ask>}
      <header className={`person-head ${hue(id)}`}>
        <Avatar person={id} id={p.cover} name={p.name} />
        <div>
          <h1>{p.name}</h1>
          <p>{p.model ? <>{plural(p.matched, 'photo')} found{doubts > 0 && <>, {plural(doubts, 'face')} to check</>}</> : training ? 'Learning this face now' : p.waiting ? `${plural(p.waiting, 'photo')} added. Click Train when you are ready.` : 'Add photos, then click Train'}</p>
        </div>
        <div className="actions">
          <Pin p={p} />
          <HideAll name={p.name} query={`person=${id}&state=match`} kind="person" />
          <button onClick={() => setAsking('rename')}>Rename</button><button onClick={() => setAsking('forget')}>Forget</button>
          <button className="primary" disabled={!p.matched} onClick={() => go(`/sort/${id}`)}>Sort {p.matched ? n(p.matched) : ''} photos into a folder</button>
        </div>
      </header>
      <div className="tabs" role="group" aria-label="Sections">
        <button aria-pressed={tab === 'photos'} onClick={() => setTab('photos')}>Photos</button>
        <button aria-pressed={tab === 'story'} onClick={() => setTab('story')}>Story</button>
        <button aria-pressed={tab === 'check'} onClick={() => setTab('check')}>Improve accuracy{doubts > 0 && ` (${n(doubts)})`}</button>
        <button aria-pressed={tab === 'model'} onClick={() => setTab('model')}>What it learned</button>
      </div>
      {tab === 'photos' && (p.model || p.matched
        ? <PhotoGrid person={p} query={`person=${id}&state=match`} empty={<Empty title={`No photos of ${p.name} yet`}>
          Add more photo folders to the library, or check the uncertain matches under Improve accuracy.</Empty>} />
        : <Teach p={p} training={training} />)}
      {tab === 'story' && <Story p={p} />}
      {tab === 'check' && <Check p={p} training={training} onLeft={setOpen} />}
      {tab === 'model' && <Model p={p} training={training} />}
    </>
  )
}

function Teach({ p, compact, training }: { p: Person; compact?: boolean; training: boolean }) {
  const { notify, refresh } = useApp()
  const [busy, setBusy] = useState(false)
  const s = useStaged()
  const total = s.files.length + p.waiting
  const train = async () => {
    setBusy(true)
    try {
      await s.upload(p.id)
      await post(`/people/${p.id}/train`)
    } catch (e) { notify((e as Error).message, true) } finally { setBusy(false); refresh() }
  }
  return (
    <div className="teach">
      <Staged s={s} name={p.name} compact={compact} />
      {p.waiting > 0 && !training && <p>{plural(p.waiting, 'photo')} already in {p.name}'s folder, not trained on yet.</p>}
      {(total > 0 || training) && <button className="primary big" disabled={busy || training || !total} onClick={train}>
        {training ? 'Training…' : `Train with ${plural(total, 'new photo')}`}</button>}
    </div>
  )
}

const cardKey = (c: Card) => `${c.why === 'again' ? 'again' : 'first'} ${c.face_id}`
const LEARN_EVERY = 24
const WHY: Record<Card['why'], (name: string) => string> = {
  doubt: name => `VisageFolio is not sure this is ${name}.`,
  'new-look': name => `This looks different from the photos of ${name} it knows. A yes teaches it a new look.`,
  check: name => `A quick check that ${name} is being recognised correctly.`,
  again: name => `You answered No here, but it looks very much like ${name}'s other photos. Please check once more.`,
  reference: name => `This came from ${name}'s own folder. Is this the right face?`,
}

/** The app asks; every answer becomes training data. */
function Check({ p, training, onLeft }: { p: PersonDetail; training: boolean; onLeft: (left: number) => void }) {
  const { notify, refresh } = useApp()
  const [cards, setCards] = useState<Card[] | null>(null)
  const [at, setAt] = useState(0)
  const [photo, setPhoto] = useState<PhotoDetail | null>(null)
  const saving = useRef<Promise<unknown>>(Promise.resolve())
  const answered = useRef(0)
  const version = p.model?.version ?? 0

  const [left, setLeft] = useState<number | null>(null)     // doubts still open, the one on screen included
  useEffect(() => { if (left !== null) onLeft(left) }, [left, onLeft])
  const [more, setMore] = useState(true)
  const [total, setTotal] = useState(0)                  // answers given since this page was opened
  const asked = useRef(new Set<string>())
  const fetching = useRef(0)
  const place = useRef(0)
  place.current = at

  /** Get the next questions. Whatever is on screen stays there; the questions after it are replaced or added to. */
  const load = async (fresh: boolean) => {
    const turn = ++fetching.current
    try {
      await saving.current
      const got = await get<{ left: number; cards: Card[] }>(`/people/${p.id}/review?limit=48${asked.current.size ? '&doubts=true' : ''}`)
      if (turn !== fetching.current) return
      setCards(old => {
        const keep = old ? (fresh ? old.slice(0, place.current + 1) : old) : []
        const have = new Set(keep.map(cardKey))
        const next = got.cards.filter(c => !have.has(cardKey(c)) && !asked.current.has(cardKey(c)))
        setMore(next.length > 0)
        return [...keep, ...next]
      })
      setLeft(got.left)
    } catch (e) { notify((e as Error).message, true) } finally { if (turn === fetching.current) fetching.current = 0 }
  }
  useEffect(() => { load(true) }, [p.id, version])
  useEffect(() => { if (cards && more && !fetching.current && cards.length - at < 10) load(false) }, [at, cards, more])
  const card = cards?.[at]
  useEffect(() => {
    setPhoto(null)
    if (!card) return
    let live = true
    get<PhotoDetail>(`/photos/${card.photo_id}`).then(d => live && setPhoto(d), () => {})
    const next = cards?.[at + 1]
    if (next) new Image().src = full(next.photo_id, next.face_id)
    return () => { live = false }
  }, [card?.face_id])

  const learn = async () => {
    answered.current = 0
    await saving.current
    await post(`/people/${p.id}/train`)
    refresh()
  }
  const answer = (value: number) => {
    if (!card) return
    const face_id = card.face_id
    answered.current += value >= 0 ? 1 : 0
    asked.current.add(cardKey(card))
    setAt(i => i + 1)
    if (card.why !== 'new-look' && card.why !== 'check') setLeft(x => Math.max((x ?? 1) - 1, 0))      // the others are extra
    setTotal(x => x + 1)
    saving.current = saving.current.then(() => post(`/people/${p.id}/labels`, { labels: [{ face_id, value }] }))
      .catch(e => notify(`That answer was not saved. ${e.message}`, true))
    // Learning every so often means the next questions come from a model that knows the latest answers.
    if (answered.current >= LEARN_EVERY || (at + 1 === cards!.length && answered.current)) learn().catch(e => notify(e.message, true))
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || (e.target as HTMLElement).closest('input,dialog')) return
      const v = { y: 1, n: 0, s: -1 }[e.key.toLowerCase()]
      if (v !== undefined) answer(v)
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  })

  if (!card && (training || (cards && more))) return <Empty title="Learning from your answers">New questions appear here if it still has doubts.</Empty>
  if (!cards) return <p className="quiet pad">Finding the most useful photos to ask about…</p>
  if (!card) return (
    <>
      <Empty title={p.matched ? 'No doubts left' : 'Nothing to check yet'}>
        {p.matched ? `VisageFolio has no more questions about ${p.name}. More reference photos can still help with looks it has not seen.`
          : 'Questions appear once this face has been learned and your library has been scanned.'}</Empty>
      <Teach p={p} compact training={training} />
    </>)
  const f = photo?.faces.find(x => x.id === card.face_id)
  return (
    <div className={`check ${hue(p.id)}`}>
      <div className="stage"><div className="room">
        {photo && <div className="photo" key={card.face_id} style={{ aspectRatio: `${photo.w} / ${photo.h}`, '--ratio': photo.w / photo.h } as React.CSSProperties}>
          <img src={full(photo.id, photo.duration === null ? undefined : card.face_id)} alt={photo.name} />
          {f && <span className="mark match" style={{
            left: `${(f.x1 - (f.x2 - f.x1) * 0.22) * 100}%`, top: `${(f.y1 - (f.y2 - f.y1) * 0.18) * 100}%`,
            width: `${(f.x2 - f.x1) * 144}%`, height: `${(f.y2 - f.y1) * 136}%`,
          }}><span className="ring" /></span>}
        </div>}
      </div></div>
      <aside>
        <header><img className="face-big" src={face(card.face_id)} alt="The face in question" /><h2>Is this {p.name}?</h2></header>
        <p>{WHY[card.why](p.name)}</p>
        <div className="answers">
          <button className="yes" onClick={() => answer(1)}>Yes <kbd>Y</kbd></button>
          <button className="no" onClick={() => answer(0)}>No <kbd>N</kbd></button>
          <button onClick={() => answer(-1)}>Can't tell <kbd>S</kbd></button>
        </div>
        <progress value={total} max={total + Math.max(left ?? 0, 1)} aria-label="Questions answered" />
        <p><b>{left ? `${plural(left, 'face')} left to check` : 'Only a few extra checks left'}</b>{total > 0 && <span className="quiet">, {n(total)} answered now</span>}</p>
        <p className="quiet">{training ? 'Learning from your answers. You can keep going.' : `It learns after every ${LEARN_EVERY} answers. Stop whenever you like; answers are saved.`}</p>
        {answered.current > 0 && !training && <button onClick={() => learn().catch(e => notify(e.message, true))}>
          Learn from {plural(answered.current, 'answer')} now</button>}
      </aside>
    </div>
  )
}

const Fact = ({ value, children }: { value: string; children: ReactNode }) => <li><b>{value}</b><span>{children}</span></li>

function Model({ p, training }: { p: PersonDetail; training: boolean }) {
  const { run, busy } = useAction()
  const [strict, setStrict] = useState(p.strictness)
  useEffect(() => setStrict(p.strictness), [p.strictness])
  const m = p.model
  const c = p.coverage
  const others = (m?.strangers ?? 0) + (m?.known_negatives ?? 0)
  const wrong = Math.round((m?.false_accept ?? 0) * others)
  const yes = p.training.filter(t => t.value === 1), no = p.training.filter(t => t.value === 0), ask = p.training.filter(t => t.value === -1 && t.source === 'reference')
  const answer = (face_id: number, value: number) => run(() => post(`/people/${p.id}/labels`, { labels: [{ face_id, value }] }))
  return (
    <div className={`model ${hue(p.id)}`}>
      <section className="slab">
        <h2>How well it knows {p.name}</h2>
        {!m ? <p>Not trained yet.</p> : !m.validated ? <p>This is a starter model from {plural(m.photos, 'photo')}. {m.note}</p> : <>
          <ul className="facts">
            <Fact value={pct(m.recall!)}>of {p.name}'s photos were recognised when hidden from training</Fact>
            {m.recall_tough != null && <Fact value={pct(m.recall_tough)}>recognised after blurring, darkening or covering part of the face</Fact>}
            <Fact value={wrong ? n(wrong) : 'None'}>of {n(others)} other faces {wrong === 1 ? 'was' : 'were'} mistaken for {p.name}</Fact>
          </ul>
          <p className="quiet">Measured on photos held out in turn, not on photos it had already seen. Version {m.version}, trained in {m.seconds} seconds
            on {m.device} from {plural(m.photos, 'photo')}.
            {m.kind === 'baseline' && ` Two models competed, and matching against ${p.name}'s average face beat the trained network this time, so that is in use. More varied photos usually change this.`}</p>
        </>}
        {!!m?.set_aside && <p className="bad">{plural(m.set_aside, 'photo')} looked like someone else and {m.set_aside === 1 ? 'was' : 'were'} left
          out of training. Look through the faces below and choose “Not {p.name}” on any that are wrong.</p>}
        {c.tips.length > 0 && <div className="tips"><h3>What would help most</h3><ul>{c.tips.map(t => <li key={t}>{t}</li>)}</ul></div>}
        <button disabled={training || busy || !c.photos && !p.references} onClick={() => run(() => post(`/people/${p.id}/train`))}>
          {training ? 'Training…' : p.new_answers > 0 && m ? `Retrain with ${plural(p.new_answers, 'new answer')}` : 'Train again'}</button>
      </section>
      <section className="slab">
        <h2>How careful to be</h2>
        <label className="field">When filing photos of {p.name}
          <input type="range" min={-2} max={4} step={0.5} value={strict} onChange={e => setStrict(+e.target.value)}
            onPointerUp={() => run(() => patch(`/people/${p.id}`, { strictness: strict }))}
            onKeyUp={() => run(() => patch(`/people/${p.id}`, { strictness: strict }))} /></label>
        <div className="ends"><span>Find more photos</span><span>Avoid mistakes</span></div>
      </section>
      {ask.length > 0 && <section className="slab">
        <h2>Which face is {p.name}?</h2>
        <p>These reference photos show several people, or a face unlike the others. They are not used until you confirm.</p>
        <ul className="faces">{ask.map(t => <li key={t.face_id}><img src={face(t.face_id)} alt="" />
          <div><button onClick={() => answer(t.face_id, 1)}>Yes</button><button onClick={() => answer(t.face_id, 0)}>No</button></div></li>)}</ul>
      </section>}
      <section className="slab">
        <h2>Learned from {plural(yes.length, 'face')}</h2>
        <Teach p={p} compact training={training} />
        <ul className="faces">{yes.map(t => <li key={t.face_id}><img src={face(t.face_id)} alt="" loading="lazy" />
          <div><button onClick={() => answer(t.face_id, 0)} disabled={busy}>Not {p.name}</button></div></li>)}</ul>
        <p className="path">{p.folder}</p>
      </section>
      {no.length > 0 && <section className="slab">
        <h2>Known not to be {p.name}</h2>
        <ul className="faces">{no.map(t => <li key={t.face_id}><img src={face(t.face_id)} alt="" loading="lazy" />
          <div><button onClick={() => run(() => removeLabel(p.id, t.face_id))} disabled={busy}>Undo</button></div></li>)}</ul>
      </section>}
      {p.history.length > 1 && <section className="slab">
        <h2>Versions</h2>
        <p className="quiet">Each version is tested on all the photos it had, so scores can dip when you add harder ones.</p>
        <div className="scroll"><table><thead><tr><th>Version</th><th>Trained</th><th>Photos</th><th>Recognised</th><th>Difficult photos</th></tr></thead>
          <tbody>{[...p.history].reverse().map(h => <tr key={h.version}><td>{h.version}</td><td>{when(h.at)}</td><td>{h.photos}</td>
            <td>{h.recall != null ? pct(h.recall) : 'Not measured'}</td><td>{h.recall_tough != null ? pct(h.recall_tough) : 'Not measured'}</td></tr>)}</tbody></table></div>
      </section>}
    </div>
  )
}

// --- sorting --------------------------------------------------------------------------------------

export function SortView({ status, jobs }: { status: Status | null; jobs: Job[] }) {
  const { people, tick } = useApp()
  const preset = Number(location.hash.split('/')[2]) || null
  const [chosen, setChosen] = useState<number[]>(preset ? [preset] : [])
  const [mode, setMode] = useState<'move' | 'copy'>('move')
  const [dest, setDest] = useState('')
  const [layout, setLayout] = useState<Layout>(status?.layout ?? 'person')
  const [videos, setVideos] = useState(true)
  const [picking, setPicking] = useState(false)
  const [plan, setPlan] = useState<Preview | null>(null)
  const [error, setError] = useState('')
  const { run, busy } = useAction()
  const { data: saved } = useData<Settings>('/settings')
  const begun = useRef(false)
  useEffect(() => {
    if (!saved || begun.current) return
    begun.current = true
    setDest(saved.dest); setLayout(saved.layout); setMode(saved.mode); setVideos(saved.sort_videos)
  }, [saved])
  useEffect(() => {
    setError('')
    if (!chosen.length || !dest) { setPlan(null); return }
    let live = true
    post<Preview>('/sort/preview', { people: chosen, mode, dest, layout, videos }).then(d => live && setPlan(d), e => { if (live) { setPlan(null); setError(e.message) } })
    return () => { live = false }
  }, [chosen.join(), mode, dest, layout, videos, tick])
  const ready = people.filter(p => p.matched > 0)
  const toggle = (id: number) => setChosen(c => (c.includes(id) ? c.filter(x => x !== id) : [...c, id]))
  const verb = mode === 'move' ? 'Move' : 'Copy'
  return (
    <>
      <header className="head"><h1>Sort into folders</h1></header>
      {!ready.length ? <Empty title="No matches to sort yet">Teach VisageFolio a face and add your photo folders first. Matched photos then show up here.</Empty> : (
        <div className="sort">
          <fieldset><legend>Whose photos?</legend>
            <ul className="choose">{ready.map(p => <li key={p.id}><label className={hue(p.id)}>
              <input type="checkbox" checked={chosen.includes(p.id)} onChange={() => toggle(p.id)} />
              <Avatar person={p.id} id={p.cover} name={p.name} />{p.name}<span className="quiet">{plural(p.matched, 'photo')}</span></label></li>)}</ul>
          </fieldset>
          <fieldset><legend>What should happen to them?</legend>
            <label className="radio"><input type="radio" name="mode" checked={mode === 'move'} onChange={() => setMode('move')} />
              <span><strong>Move them</strong> out of their current folders</span></label>
            <label className="radio"><input type="radio" name="mode" checked={mode === 'copy'} onChange={() => setMode('copy')} />
              <span><strong>Copy them</strong> and leave the originals where they are</span></label>
            {!!status?.videos && <label className="radio apart"><input type="checkbox" checked={videos} onChange={e => setVideos(e.target.checked)} />
              <span><strong>Include videos</strong> they appear in</span></label>}
          </fieldset>
          <fieldset><legend>How should each person's folder be arranged?</legend>
            {([['person', 'One folder', 'Asha / photo.jpg'], ['year', 'By year', 'Asha / 2024 / photo.jpg'], ['month', 'By year and month', 'Asha / 2024 / 06 June / photo.jpg']] as const).map(([v, title, example]) => (
              <label key={v} className="radio"><input type="radio" name="layout" checked={layout === v} onChange={() => setLayout(v)} />
                <span><strong>{title}</strong> <span className="quiet">{example}</span></span></label>))}
          </fieldset>
          <fieldset><legend>Where to?</legend>
            <p className="path">{dest || 'No folder chosen'}</p>
            <button type="button" onClick={() => setPicking(true)}>Choose folder</button>
          </fieldset>
          <div className="outcome">
            {error ? <p className="bad" role="alert">{error}</p> : !chosen.length ? <p>Choose at least one person.</p> : !plan ? <p className="quiet">Checking…</p> : <>
              <ul>{plan.per_person.map(x => <li key={x.id}><b>{n(x.count)}</b> into <span className="path">{x.folder}</span></li>)}</ul>
              {mode === 'move' && plan.copies > 0 && <p>{plural(plan.copies, 'photo')} will be copied instead of moved, because they show more than one chosen person or are already filed for someone else ({bytes(plan.copy_bytes)}).</p>}
              {plan.already > 0 && <p className="quiet">{plural(plan.already, 'photo')} already in place.</p>}
              {plan.missing > 0 && <p className="quiet">{plural(plan.missing, 'photo')} no longer at their old location; scan the library to update it.</p>}
              <button className="primary big" disabled={busy || !plan.total}
                onClick={() => run(() => post('/sort', { people: chosen, mode, dest, layout, videos }))}>{plan.total ? `${verb} ${[plan.total > plan.videos && plural(plan.total - plan.videos, 'photo'), plan.videos && plural(plan.videos, 'video')].filter(Boolean).join(' and ')}` : 'Nothing left to sort'}</button>
              <p className="quiet">Existing files are never overwritten, uncertain matches stay where they are, and you can undo this below.</p>
              <Working jobs={jobs} kinds={['sort', 'undo']} />
            </>}
          </div>
        </div>)}
      <History />
      {picking && <FolderPicker title="Choose where sorted photos go" action="Use this folder" naming
        onPick={p => { setDest(p); setPicking(false) }} onClose={() => setPicking(false)} />}
    </>
  )
}

const DID: Record<string, string> = { move: 'Moved', copy: 'Copied', aside: 'Set aside' }

/** What was moved, copied or set aside, each with a way back. */
export function History({ mode }: { mode?: string }) {
  const { notify } = useApp()
  const { data } = useData<Batch[]>('/batches')
  const { run, busy } = useAction()
  const batches = data?.filter(b => !mode || b.mode === mode) ?? []
  if (!batches.length) return null
  return (
    <section>
      <h2>{mode ? 'Set aside earlier' : 'History'}</h2>
      <ul className="history">{batches.map(b => (
        <li key={b.id}>
          <div><strong>{b.people.join(', ')}</strong>
            <span>{b.undone_at ? 'Undone' : `${DID[b.mode]} ${plural(b.done, 'photo')}`}{b.failed > 0 && `, ${n(b.failed)} failed`}, {when(b.created_at)}</span>
            <span className="path">{b.dest}</span></div>
          {!b.undone_at && b.done > 0 && <>
            <button onClick={() => post('/open', { path: b.dest }).catch(e => notify(e.message, true))}>Open folder</button>
            <button disabled={busy} onClick={() => run(() => post(`/batches/${b.id}/undo`))}>{b.mode === 'aside' ? 'Put back' : 'Undo'}</button></>}
        </li>))}</ul>
    </section>
  )
}
