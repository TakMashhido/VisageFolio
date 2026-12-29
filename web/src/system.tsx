import { useEffect, useState, type CSSProperties, type ReactNode } from 'react'
import { bytes, del, get, lasting, n, patch, plural, post, when } from './api'
import type { Ended, Folder, Job, Layout, Person, Settings, Status, Step, Storage } from './api'
import { Ask, Avatar, Empty, FolderPicker, hue, Icon, useAction, useApp, useData } from './components'

// --- how the app looks: kept in this browser, not in the library ------------------------------------

export const look = (key: 'theme' | 'grid' | 'messages' | 'motion') => localStorage.getItem(key) ?? ''
export const paint = () => {
  document.documentElement.style.colorScheme = look('theme')
  document.documentElement.toggleAttribute('data-calm', look('motion') === 'off')
  document.documentElement.style.setProperty('--row', ({ small: '7.5rem', large: '16rem' } as Record<string, string>)[look('grid')] ?? '11rem')
}

// --- activity -------------------------------------------------------------------------------------

type Told = Pick<Ended, 'kind' | 'title' | 'result'>
const DONE: Record<string, (j: Told) => string> = {
  setup: () => 'VisageFolio is ready.',
  renew: j => j.result ? `Looked at ${plural(j.result.faces, 'face')} again and learned ${plural(j.result.people, 'person', 'people')} again.` : 'Everything was up to date.',
  scan: j => `${plural(j.result.indexed, 'new photo')}, ${j.result.videos ? `${plural(j.result.videos, 'new video')}, ` : ''}${plural(j.result.faces, 'face')}.` +
    (j.result.failed ? ` ${plural(j.result.failed, 'file')} could not be read.` : ''),
  train: () => 'Matches are up to date.',
  sort: j => `${j.title.startsWith('Moving') ? 'Moved' : 'Copied'} ${plural(j.result.done, 'file')}.` +
    (j.result.failed ? ` ${n(j.result.failed)} could not be filed.` : ''),
  aside: j => `Set ${plural(j.result.done, 'photo')} aside.` + (j.result.failed ? ` ${n(j.result.failed)} had changed and were left where they are.` : ''),
  twins: j => j.result.low?.extra || j.result.copy.extra || j.result.alike.extra
    ? `Found ${plural(j.result.low?.extra ?? 0, 'lower-quality copy', 'lower-quality copies')}, ${plural(j.result.copy.extra, 'exact copy', 'exact copies')} and ${plural(j.result.alike.extra, 'look-alike')}.` : 'No duplicates found.',
  clear: j => `${{ app: 'Removed', trash: 'Moved to Trash:', erase: 'Deleted' }[j.result.how as string]} ${plural(j.result.done, 'copy', 'copies')}${{ app: ' from the app', trash: '', erase: ` forever and freed ${bytes(j.result.bytes)}` }[j.result.how as string]}.` +
    (j.result.failed ? ` ${n(j.result.failed)} had changed and were left alone.` : '') +
    (j.result.gone ? ` ${plural(j.result.gone, 'photo')} had already been removed outside VisageFolio, so any copy that is left was kept.` : ''),
  dates: j => `${n(j.result.unknown ?? 0)} files do not say when they were taken. ${plural(j.result.places?.placed ?? 0, 'photo')} now ${j.result.places?.placed === 1 ? 'has' : 'have'} a place.`,
  read: j => `Looked at ${plural(j.result.read, 'photo')}. Search can find them now.`,
  words: j => `Found text in ${n(j.result.found)} of ${plural(j.result.read, 'photo')}.`,
  asker: () => 'Open a photo to ask about it.',
  trash: j => `Moved ${plural(j.result.done, 'photo')} to Trash.` + (j.result.failed ? ` ${n(j.result.failed)} could not be moved and stayed in your library.` : ''),
  restore: j => `Restored ${plural(j.result.restored, 'photo')}.` + (j.result.kept ? ` ${n(j.result.kept)} could not be put back.` : ''),
  erase: j => `Deleted ${plural(j.result.done, 'photo')} forever and freed ${bytes(j.result.bytes)}.` + (j.result.failed ? ` ${n(j.result.failed)} could not be deleted.` : ''),
  vault: j => j.result.done || j.result.card ? (j.result.done ? `Encrypted ${plural(j.result.done, 'photo')}.` : '') + (j.result.card ? ' The card moved from People to the vault.' : '') + (j.result.erased ? ` Erased ${plural(j.result.erased, 'identical copy', 'identical copies')}.` : '') +
    (j.result.failed ? ` ${n(j.result.failed)} stayed in your library: ${j.result.why}` : '') + (j.result.card === false ? ' The card stays in People until those can move, too.' : '') + (j.result.left || j.result.refs_left ? ` ${plural((j.result.left ?? 0) + (j.result.refs_left ?? 0), 'other file')} could not be erased.` : '') : `Nothing was moved. ${j.result.why}`,
  unvault: j => `Put back ${plural(j.result.restored, 'photo')}.` + (j.result.card ? ' The card is in People again.' : '') + (j.result.kept ? ` ${n(j.result.kept)} stayed in the vault, because the folder is not there or the disk is full.` : '') +
    (j.result.outside ? ` ${n(j.result.outside)} went to folders outside your library.` : ''),
  'vault-erase': j => `Deleted ${plural(j.result.done, 'photo')} forever and freed ${bytes(j.result.bytes)}.`,
  undo: j => `Put back ${plural(j.result.restored, 'file')}.` + (j.result.kept ? ` ${n(j.result.kept)} had changed and were left alone.` : ''),
}
export const outcome = (j: Told) => { try { return DONE[j.kind]?.(j) ?? 'Finished.' } catch { return 'Finished.' } }

const RESUMES = 'What is done so far is kept, and the next run carries on from there.'
const STOPPING: Record<string, string> = {
  scan: RESUMES, read: RESUMES, words: 'What is done so far is kept. Stopped text reading waits until you click Continue on this page. It pauses by itself for other tasks.',
  renew: `Your matches stay as they are until this is finished. ${RESUMES}`,
  sort: 'Photos already filed stay filed. You can undo them under Sort into folders.',
  trash: 'What you deleted stays in Trash. Files not moved yet are moved the next time you delete something or start the app.',
  erase: 'Photos already deleted cannot be brought back. The rest stay in Trash.',
  clear: 'Copies already deleted stay deleted. The rest stay in your library or in Trash.',
  vault: 'Photos already encrypted stay in the vault. The rest stay in your library.', unvault: 'Photos already put back stay in your library. The rest stay in the vault.',
  dates: RESUMES, aside: 'Photos already set aside stay there. You can put them back under Tidy up.',
}
const GOTO: Record<string, [string, string]> = {
  scan: ['Open library', '/library'], sort: ['See or undo', '/sort'], undo: ['Open history', '/sort'], twins: ['Open Tidy up', '/tidy'], clear: ['Open Tidy up', '/tidy'], dates: ['Open Places', '/places'], aside: ['See or put back', '/tidy'],
  trash: ['Open Trash', '/trash'], restore: ['Open library', '/library'], erase: ['Open Trash', '/trash'],
}
const where = (j: { kind: string; key: string }) => (j.kind === 'train' ? ['Open person', `/people/${j.key}`] : GOTO[j.kind])
const pct = (x: number) => `${Math.floor(x * 100)}%`
/** The counts and speed that follow the step's name in a message. */
const detail = (j: Job) => j.message.split(': ').slice(1).join(': ')

function Steps({ steps }: { steps: Step[] }) {
  return (
    <ol className="steps">{steps.map(s => (
      <li key={s.name} aria-current={s.current ? 'step' : undefined}>
        <span className="dot" aria-hidden>{!s.current && <Icon name="tick" />}</span>
        <span>{s.name}</span>
        <span className="quiet">{s.total !== null && `${n(s.done!)} of ${n(s.total)}, `}{lasting(s.seconds)}</span></li>))}</ol>
  )
}

function Now({ j }: { j: Job }) {
  const { notify } = useApp()
  const [stopping, setStopping] = useState(false)
  const step = j.steps.find(s => s.current)
  return (
    <section className="slab now" aria-label="Running now">
      <header>
        <div><h2>{j.title}</h2><p>{stopping ? 'Stopping' : step?.name ?? 'Starting'}</p></div>
        <strong className="much">{pct(j.progress)}</strong>
      </header>
      <div className="bar" style={{ '--at': j.progress } as CSSProperties}>
        <progress value={j.progress} aria-label={`${step?.name ?? j.title}, ${pct(j.progress)}`} /><i aria-hidden /><img src="/icon.svg" alt="" /></div>
      <dl className="told">
        {detail(j) && <div><dt>Done</dt><dd>{detail(j)}</dd></div>}
        <div><dt>Time left in this step</dt><dd>{j.left === null ? 'Not known yet' : `About ${lasting(j.left)}`}</dd></div>
        {j.started_at && <div><dt>Running for</dt><dd>{lasting(Date.now() / 1000 - j.started_at)}</dd></div>}
      </dl>
      {j.steps.length > 1 && <Steps steps={j.steps} />}
      {j.kind !== 'undo' && j.kind !== 'setup' && <div className="stop">
        <button disabled={stopping} onClick={() => { setStopping(true); post(`/jobs/${j.id}/cancel`).catch(e => { setStopping(false); notify(e.message, true) }) }}>
          {stopping ? 'Stopping…' : 'Stop'}</button>
        {STOPPING[j.kind] && <p className="quiet">{STOPPING[j.kind]}</p>}</div>}
    </section>
  )
}

function Past({ j }: { j: Ended }) {
  const link = where(j)
  const failed = j.state === 'failed'
  return (
    <li className={failed ? 'wrong' : ''}>
      <div>
        <strong>{j.title}</strong>
        <span className={failed ? 'bad' : ''}>{failed ? `Did not finish. ${j.error ?? ''}` : j.state === 'cancelled' ? 'Stopped before the end.' : outcome(j)}</span>
        <span className="quiet">{when(j.finished_at)}, took {lasting(j.finished_at - j.started_at)}</span>
        {j.steps.length > 1 && <details><summary>Steps</summary><Steps steps={j.steps} /></details>}
      </div>
      {link && <a className="button" href={`#${link[1]}`}>{link[0]}</a>}
    </li>
  )
}

const Meter = ({ name, done, total, children }: { name: string; done: number; total: number; children?: ReactNode }) => (
  <li><b>{name}</b><span className="quiet">{total && done >= total ? 'All done' : `${n(done)} of ${n(total)}`}</span>
    <progress value={total ? done / total : 0} aria-label={name} />{children}</li>)

export function ActivityView({ jobs }: { jobs: Job[] }) {
  const { status: shared, notify, refresh } = useApp()
  const { data: past } = useData<Ended[]>('/activity')
  const { run, busy } = useAction()
  const [fresh, setFresh] = useState<Status | null>(null)
  const [clearing, setClearing] = useState(false)
  const running = jobs.find(j => j.state === 'running'), waiting = jobs.filter(j => j.state === 'queued')
  // The shared status only reloads when a job ends; these bars should move while one runs.
  useEffect(() => {
    setFresh(null)
    if (!running) return
    const t = setInterval(() => get<Status>('/status').then(setFresh, () => {}), 5000)
    return () => clearInterval(t)
  }, [running?.id])
  const status = fresh ?? shared
  const works = (...kinds: string[]) => jobs.some(j => kinds.includes(j.kind))
  return (
    <>
      <header className="head"><h1>Activity</h1>
        {!!status?.photos && !works('scan') && <button disabled={busy} onClick={() => run(() => post('/scan'))}>Scan for new photos</button>}</header>
      {running ? <Now key={running.id} j={running} /> : !waiting.length && <section className="slab"><h2>Nothing is running</h2>
        <p>Scans, training and sorting show their progress here. You can keep using the rest of the app meanwhile.</p></section>}
      {waiting.length > 0 && <section>
        <h2>Up next</h2>
        <ol className="history">{waiting.map(j => (
          <li key={j.id}><div><strong>{j.title}</strong><span className="quiet">{j.kind === 'words' ? 'Carries on when the other tasks are done' : 'Starts when the task before it ends'}</span></div>
            <button onClick={() => post(`/jobs/${j.id}/cancel`).then(refresh, e => notify(e.message, true))}>Remove</button></li>))}</ol>
      </section>}
      {!!status?.photos && <section>
        <h2>Your library</h2>
        <ul className="meters">
          {status.search.ready && <Meter name="Searchable by what it shows" {...status.search}>
            {status.search.done < status.search.total && !works('read', 'scan') && <button disabled={busy} onClick={() => run(() => post('/search/start'))}>Continue</button>}</Meter>}
          {status.text.ready && <Meter name="Read for text" {...status.text}>
            {status.text.done < status.text.total && !works('words') && <button disabled={busy} onClick={() => run(() => post('/text/start'))}>Continue</button>}</Meter>}
        </ul>
        <p className="quiet">{plural(status.photos, 'photo and video', 'photos and videos')} with {plural(status.faces, 'face')}. {status.unreadable > 0 && <a href="#/library?state=error">{plural(status.unreadable, 'file')} could not be read</a>}</p>
      </section>}
      {!!past?.length && <section>
        <header className="head"><h2>Finished</h2><button onClick={() => setClearing(true)}>Clear list</button></header>
        <ul className="history">{past.map(j => <Past key={j.id} j={j} />)}</ul>
      </section>}
      {clearing && <Ask title="Clear this list?" action="Clear list" onClose={() => setClearing(false)} onDone={() => run(() => del('/activity'))}>
        Only the list of finished tasks goes. You can still undo a sort from Sort into folders.</Ask>}
    </>
  )
}

/** One line in the page itself for a task started from it. */
export function Working({ jobs, kinds }: { jobs: Job[]; kinds: string[] }) {
  const j = jobs.find(x => kinds.includes(x.kind))
  return j ? <p className="working" role="status"><a href="#/activity">{j.title}{j.state === 'queued' ? ', waiting for its turn' : ''}</a></p> : null
}

// --- settings -------------------------------------------------------------------------------------

const Row = ({ title, children, control }: { title: string; children?: ReactNode; control: ReactNode }) => (
  <div className="pref"><div><b>{title}</b>{children && <span>{children}</span>}</div>{control}</div>)

const Switch = ({ title, children, on, onChange }: { title: string; children?: ReactNode; on: boolean; onChange: (on: boolean) => void }) => (
  <label className="pref"><div><b>{title}</b>{children && <span>{children}</span>}</div>
    <input type="checkbox" role="switch" checked={on} onChange={e => onChange(e.target.checked)} /></label>)

function Choice<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: readonly (readonly [T, string])[]; onChange: (v: T) => void }) {
  return <div className="tabs" role="group" aria-label={label}>{options.map(([v, t]) => (
    <button key={v} aria-pressed={v === value} onClick={() => onChange(v)}>{t}</button>))}</div>
}

function Strictness({ p }: { p: Person }) {
  const { run } = useAction()
  const [x, setX] = useState(p.strictness)
  useEffect(() => setX(p.strictness), [p.strictness])
  const save = () => { if (x !== p.strictness) run(() => patch(`/people/${p.id}`, { strictness: x })) }
  return (
    <li className={hue(p.id)}><Avatar person={p.id} id={p.cover} name={p.name} /><b>{p.name}</b>
      <div><input type="range" min={-2} max={4} step={0.5} value={x} aria-label={`How careful to be with ${p.name}`}
        onChange={e => setX(+e.target.value)} onPointerUp={save} onKeyUp={save} onBlur={save} />
        <div className="ends"><span>Find more photos</span><span>Avoid mistakes</span></div></div></li>
  )
}

export function SettingsView({ jobs }: { jobs: Job[] }) {
  const { status, people, notify, refresh } = useApp()
  const { data: loaded, error } = useData<Settings>('/settings')
  const { data: folders } = useData<Folder[]>('/folders')
  const [storage, setStorage] = useState<Storage | null>(null)
  const { run, busy } = useAction()
  const [mine, setMine] = useState<Partial<Settings>>({})
  const [picking, setPicking] = useState<'folder' | 'dest' | null>(null)
  const [removing, setRemoving] = useState<Folder | null>(null)
  const [, redraw] = useState(0)
  useEffect(() => { get<Storage>('/storage').then(setStorage, () => {}) }, [])
  useEffect(() => setMine({}), [loaded])
  const s = loaded && { ...loaded, ...mine }
  const save = (change: Partial<Settings>) => {
    setMine(m => ({ ...m, ...change }))
    patch('/settings', change).then(refresh, e => { setMine({}); notify(e.message, true) })
  }
  const wear = (key: 'theme' | 'grid' | 'messages' | 'motion', v: string) => {
    localStorage.setItem(key, v)
    if (key === 'theme' && look('motion') !== 'off') document.startViewTransition?.(paint) ?? paint()
    else paint()
    redraw(x => x + 1)
  }
  const open = (path: string) => post('/open', { path }).catch(e => notify(e.message, true))
  const works = (kind: string) => jobs.some(j => j.kind === kind)
  if (error) return <Empty title="Settings could not be loaded">{error}</Empty>
  if (!s || !status) return <p className="quiet pad">Loading…</p>
  const size = (b?: number) => (storage ? bytes(b ?? 0) : 'Measuring…')
  const model = (name: string, about: string, ready: boolean, taken: number | undefined, start: string, kind: string) => (
    <Row title={name} control={ready ? <span className="on">On, {size(taken)}</span> : works(kind) ? <a href="#/activity">Getting ready</a>
      : <button className="primary" disabled={busy} onClick={() => run(() => post(start))}>Turn on</button>}>{about}</Row>)
  return (
    <div className="settings">
      <header className="head"><h1>Settings</h1></header>

      <section className="slab">
        <h2>Photo folders</h2>
        {folders?.length ? <ul className="folders">{folders.map(f => (
          <li key={f.id}><span className="path">{f.path}</span><span className="quiet">{f.online ? plural(f.photos, 'photo') : 'Not connected'}</span>
            <button onClick={() => setRemoving(f)}>Remove</button></li>))}</ul> : <p>No folders yet. VisageFolio looks through the ones you add and every folder inside them.</p>}
        <div className="actions">
          <button className="primary" disabled={!status.ready} onClick={() => setPicking('folder')}>Add photo folder</button>
          {!!folders?.length && <button disabled={busy || !status.ready || works('scan')} onClick={() => run(() => post('/scan'))}>Scan for new photos</button>}</div>
        <Working jobs={jobs} kinds={['scan']} />
        <Switch title="Scan when VisageFolio starts" on={s.scan_on_start} onChange={v => save({ scan_on_start: v })}>Finds photos you added since last time.</Switch>
        <Switch title="Look for people in videos" on={s.videos} onChange={v => save({ videos: v })}>Videos take longer than photos. When this is off, scans skip new videos until you turn it on again.</Switch>
      </section>

      <section className="slab">
        <h2>AI features</h2>
        <p>Everything runs on this computer. Turning a feature on downloads its model once.</p>
        {model('Face recognition', 'Finds faces and learns the people you name.', status.ready, storage?.models.faces, '/setup', 'setup')}
        {model('Smart search', 'Finds photos by what they show, and sorts them into collections.', status.search.ready, storage?.models.search, '/search/start', 'read')}
        {model('Text in photos', 'Finds screenshots, documents and signs by the words in them.', status.text.ready, storage?.models.text, '/text/start', 'words')}
        {status.text.ready && <Switch title="Read text in the background" on={s.auto_text} onChange={v => save({ auto_text: v })}>
          {status.text.done < status.text.total ? `${n(status.text.done)} of ${n(status.text.total)} photos read. Turning this off stops the reading and keeps what is done.` : 'Reads new photos after each scan.'}</Switch>}
        {model('Ask about a photo', 'Answers questions about the photo you have open.', status.ask, storage?.models.ask, '/ask/start', 'asker')}
        {status.ask && <Row title="Keep the question model ready for" control={
          <Choice label="Minutes" value={String(s.ask_minutes)} options={[['1', '1 min'], ['2', '2 min'], ['5', '5 min'], ['15', '15 min']]} onChange={v => save({ ask_minutes: +v })} />}>
          After your last question. Longer means faster answers, but text reading waits and the graphics card stays full.</Row>}
      </section>

      {people.length > 0 && <section className="slab">
        <h2>How careful to be with each person</h2>
        <ul className="careful">{people.map(p => <Strictness key={p.id} p={p} />)}</ul>
      </section>}

      <section className="slab">
        <h2>Sorting into folders</h2>
        <p>The Sort page starts with these choices, and remembers what you last used there.</p>
        <Row title="Photos are" control={<Choice label="Move or copy" value={s.mode} options={[['move', 'Moved'], ['copy', 'Copied']]} onChange={v => save({ mode: v })} />} />
        <Row title="Inside each person's folder" control={<Choice<Layout> label="Arrangement" value={s.layout} options={[['person', 'No subfolders'], ['year', 'By year'], ['month', 'By month']]} onChange={v => save({ layout: v })} />} />
        <Switch title="Include videos" on={s.sort_videos} onChange={v => save({ sort_videos: v })} />
        <Row title="Destination" control={<button onClick={() => setPicking('dest')}>Choose folder</button>}><span className="path">{s.dest || 'No folder chosen'}</span></Row>
      </section>

      <section className="slab">
        <h2>Appearance</h2>
        <p>Saved in this browser.</p>
        <Row title="Colours" control={<Choice label="Colours" value={look('theme')} options={[['', 'Same as system'], ['light', 'Light'], ['dark', 'Dark']]} onChange={v => wear('theme', v)} />} />
        <Row title="Photo size in grids" control={<Choice label="Photo size" value={look('grid')} options={[['small', 'Small'], ['', 'Medium'], ['large', 'Large']]} onChange={v => wear('grid', v)} />} />
        <Switch title="Animations" on={look('motion') !== 'off'} onChange={v => wear('motion', v ? '' : 'off')}>Movement on pages, buttons and backgrounds.</Switch>
        <Switch title="Show a message when a task finishes" on={look('messages') === 'on'} onChange={v => wear('messages', v ? 'on' : '')}>It appears over the page you are on. When off, look under Activity.</Switch>
      </section>

      <section className="slab">
        <h2>Storage</h2>
        <Row title="Data folder" control={storage && <button onClick={() => open(storage.home)}>Open folder</button>}><span className="path">{storage?.home}</span></Row>
        <Row title="People folder" control={<button onClick={() => open(status.people_dir)}>Open folder</button>}>Reference photos, one folder per person. You can add photos here yourself.</Row>
        <dl className="told">
          <div><dt>Library database</dt><dd>{size(storage?.database)}</dd></div>
          <div><dt>Previews</dt><dd>{size(storage?.previews)}</dd></div>
          <div><dt>AI models</dt><dd>{size(storage ? Object.values(storage.models).reduce((a, b) => a + b, 0) : 0)}</dd></div>
        </dl>
      </section>

      <section className="slab">
        <h2>This computer</h2>
        <dl className="told">
          <div><dt>Graphics card</dt><dd>{status.gpu?.name.replace(/NVIDIA |GeForce /g, '') ?? 'None found'}</dd></div>
          {status.gpu && <div><dt>Card memory in use</dt><dd>{(status.gpu.used / 2 ** 30).toFixed(1)} of {(status.gpu.total / 2 ** 30).toFixed(0)} GB</dd></div>}
          <div><dt>VisageFolio</dt><dd>Version {status.version}</dd></div>
        </dl>
        {!status.gpu && <p className="bad">No NVIDIA graphics card was found, so analysis is slow.</p>}
        <p><a href="#/about">About VisageFolio</a></p>
      </section>

      {picking === 'folder' && <FolderPicker title="Add a photo folder" action="Add this folder" onClose={() => setPicking(null)}
        onPick={path => { setPicking(null); run(() => post('/folders', { path })) }} />}
      {picking === 'dest' && <FolderPicker title="Choose where sorted photos go" action="Use this folder" naming onClose={() => setPicking(null)}
        onPick={dest => { setPicking(null); save({ dest }) }} />}
      {removing && <Ask title="Remove this folder?" action="Remove folder" danger onClose={() => setRemoving(null)}
        onDone={() => run(() => del(`/folders/${removing.id}`))}>
        VisageFolio forgets what it found in {removing.path}. The photos stay on your disk.</Ask>}
    </div>
  )
}
