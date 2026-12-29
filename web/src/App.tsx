import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { get, n, post } from './api'
import type { Job, Person, Status } from './api'
import { PlacesView } from './places'
import { TrashView } from './trash'
import { AboutView } from './about'
import { Ctx, Icon } from './components'
import { CollectionsView, HomeView, LibraryView, Palette, TidyView } from './explore'
import { ICON, Tile } from './icons'
import { ActivityView, look, outcome, paint, SettingsView } from './system'
import { lockNow, useUnlocked, VaultView } from './vault'
import { PeopleView, PersonView, SortView } from './views'

const useHash = () => {
  const [hash, set] = useState(location.hash.slice(1) || '/')
  useEffect(() => {
    const on = () => { set(location.hash.slice(1) || '/'); scrollTo(0, 0) }
    addEventListener('hashchange', on)
    return () => removeEventListener('hashchange', on)
  }, [])
  return hash
}

export function App() {
  const hash = useHash()
  const [status, setStatus] = useState<Status | null>(null)
  const [people, setPeople] = useState<Person[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [tick, setTick] = useState(0)
  const [offline, setOffline] = useState(false)
  const [toast, setToast] = useState<{ text: string; bad?: boolean; key: number; undo?: number } | null>(null)
  const [palette, setPalette] = useState(false)
  const [said, setSaid] = useState('')
  const [missed, setMissed] = useState(0)               // tasks that failed since the activity page was last open
  const known = useRef<Map<number, string> | null>(null)

  const refresh = useCallback(() => setTick(t => t + 1), [])
  const notify = useCallback((text: string, bad?: boolean, undo?: number) => setToast({ text, bad, undo, key: Date.now() }), [])
  const go = useCallback((h: string) => { location.hash = h }, [])

  // The vault shows only after Ctrl+Alt+V, and the same keys lock and hide it. Leaving or reloading the page locks it too.
  const [vault, setVault] = useState(false)
  const hideVault = useCallback(() => {
    lockNow().then(refresh)
    setVault(false)
    setToast(null)                                      // it may still be talking about the vault
    setSaid('')
    if (location.hash.startsWith('#/vault')) location.hash = '/'
  }, [refresh])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.code !== 'KeyV' || !e.altKey || !(e.ctrlKey || e.metaKey) || e.shiftKey || e.repeat) return
      e.preventDefault()
      if (vault) hideVault()
      else { setVault(true); location.hash = '/vault' }
    }
    addEventListener('keydown', key)
    if (vault) addEventListener('pagehide', lockNow)
    return () => { removeEventListener('keydown', key); removeEventListener('pagehide', lockNow) }
  }, [vault, hideVault])

  useEffect(() => {
    Promise.all([get<Status>('/status'), get<Person[]>('/people')]).then(
      ([s, p]) => { setStatus(s); setPeople(p); setOffline(false) }, () => setOffline(true))
  }, [tick])

  // Photos may have been copied into a person's folder while the user was in the file manager.
  useEffect(() => {
    addEventListener('focus', refresh)
    return () => removeEventListener('focus', refresh)
  }, [refresh])

  useEffect(paint, [])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const quick = (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k'
      if (!quick && (e.key !== '/' || (e.target as HTMLElement).closest('input, select, dialog'))) return
      if (document.querySelector('dialog[open]')) return
      e.preventDefault()
      setPalette(true)
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [])

  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => setToast(null), toast.bad || toast.undo ? 9000 : 5000)
    return () => clearTimeout(t)
  }, [toast])

  // Poll quickly while something runs, slowly otherwise; announce each job once when it ends.
  useEffect(() => {
    let live = true
    let timer = 0
    const poll = async () => {
      let active = false
      try {
        const js = await get<Job[]>('/jobs')
        if (!live) return
        setJobs(js)
        setOffline(o => { if (o) refresh(); return false })
        active = js.some(j => j.state === 'running' || j.state === 'queued')
        const before = known.current
        if (before) {
          for (const j of js) {
            const was = before.get(j.id)
            if (was === j.state || !['done', 'failed', 'cancelled'].includes(j.state)) continue
            refresh()
            if (j.state === 'cancelled') continue
            if (j.kind === 'vault') post('/vault/swept').catch(() => {})
            const failed = j.state === 'failed'
            const text = failed ? `${j.title} did not finish. ${j.error}` : `${j.title}: ${outcome(j)}`
            setSaid(text)
            if (failed && !location.hash.startsWith('#/activity')) setMissed(m => m + 1)
            if (look('messages') === 'on') notify(text, failed, !failed && j.kind !== 'undo' && j.result?.done ? j.result.batch : undefined)
          }
        }
        known.current = new Map(js.map(j => [j.id, j.state]))
      } catch { if (live) setOffline(true) }
      if (live) timer = window.setTimeout(poll, active ? 500 : 1500)
    }
    poll()
    return () => { live = false; clearTimeout(timer) }
  }, [notify, refresh])

  const unlocked = useUnlocked(vault, tick, refresh)
  const active = jobs.filter(j => j.state === 'running' || j.state === 'queued')
  const setup = active.find(j => j.kind === 'setup')
  const shared = useMemo(() => ({ people, status, tick, refresh, notify, go, vault, unlocked, hideVault }), [people, status, tick, refresh, notify, go, vault, unlocked, hideVault])
  const [path, rest = ''] = hash.split('?')
  const [, section, id] = path.split('/')
  const params = useMemo(() => new URLSearchParams(rest), [rest])
  useEffect(() => { if (section === 'activity') setMissed(0) }, [section])
  const running = active.find(j => j.state === 'running') ?? active[0]
  const here = (s: string) => (section === s ? 'page' : undefined)

  // One lump of clay slides to whichever page is open.
  const side = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    const nav = side.current!
    const place = () => {
      const a = nav.querySelector<HTMLElement>('.nav a[aria-current]')
      nav.style.setProperty('--at', `${a?.offsetTop ?? 0}px`)
      nav.style.setProperty('--tall', `${a?.offsetHeight ?? 0}px`)
    }
    place()
    // On a phone the pages are in one row that scrolls, so bring the open one into sight.
    const row = nav.querySelector<HTMLElement>('.nav'), here = row?.querySelector<HTMLElement>('a[aria-current]')
    if (row && here) row.scrollLeft = here.offsetLeft - (row.clientWidth - here.offsetWidth) / 2
    const watch = new ResizeObserver(place)
    watch.observe(nav)
    for (const x of nav.children) watch.observe(x)
    return () => watch.disconnect()
  }, [section, vault, !!status?.videos])

  return (
    <Ctx.Provider value={shared}>
      <a className="skip" href="#main" onClick={e => { e.preventDefault(); document.getElementById('main')?.focus() }}>Skip to content</a>
      <div className="sky" aria-hidden><i /><i /><i /></div>
      <div className="app">
        <nav className="side" aria-label="Main" ref={side}>
          <span className="glide" aria-hidden />
          <a className="brand" href="#/"><img src="/icon.svg" alt="" width="44" height="44" />VisageFolio</a>
          <button className="jump" onClick={() => setPalette(true)}><Icon name="search" />Find anything<kbd>Ctrl K</kbd></button>
          <div className="nav">
            <a href="#/" aria-current={section ? undefined : 'page'}><Tile hue="p4" d={ICON.home} />Home</a>
            <a href="#/library" aria-current={here('library')}><Tile hue="p3" d={ICON.library} />Library{status ? <span className="count">{n(status.photos)}</span> : null}</a>
            {(!!status?.videos || section === 'videos') && <a href="#/videos" aria-current={here('videos')}><Tile hue="p6" d={ICON.videos} />Videos{!!status?.videos && <span className="count">{n(status.videos)}</span>}</a>}
            <a href="#/collections" aria-current={here('collections')}><Tile hue="p2" d={ICON.collections} />Collections</a>
            <a href="#/places" aria-current={here('places')}><Tile hue="p5" d={ICON.places} />Places</a>
            <a href="#/people" aria-current={here('people')}><Tile hue="p0" d={ICON.people} />People{people.length > 0 && <span className="count">{n(people.length)}</span>}</a>
            <a href="#/tidy" aria-current={here('tidy')}><Tile hue="p7" d={ICON.tidy} />Tidy up</a>
            <a href="#/sort" aria-current={here('sort')}><Tile hue="p1" d={ICON.sort} />Sort into folders</a>
            <a href="#/trash" aria-current={here('trash')}><Tile hue="p0" d={ICON.trash} />Trash{!!status?.trash && <span className="count">{n(status.trash)}</span>}</a>
            {vault && <a href="#/vault" aria-current={here('vault')}><Tile hue="p4" d={ICON.vault} />Vault</a>}
          </div>
          <div className="nav system">
            <a href="#/activity" aria-current={here('activity')} title={running?.title}><Tile hue="p5" d={ICON.activity} /><b>Activity</b>
              {running ? <span className="count">{running.state === 'running' ? `${Math.floor(running.progress * 100)}%` : 'Waiting'}</span>
                : missed > 0 && <span className="count bad">{missed} failed</span>}
              {running && <progress value={running.progress} aria-label={running.title} />}</a>
            <a href="#/settings" aria-current={here('settings')}><Tile hue="p6" d={ICON.settings} /><b>Settings</b></a>
            <a className="roomy" href="#/about" aria-current={here('about')}><Tile hue="p3" d={ICON.about} /><b>About</b></a>
          </div>
          {!vault && <div className="foot">
            {status?.gpu ? <p title={status.gpu.name}>{status.gpu.name.replace(/NVIDIA |GeForce | Laptop GPU/g, '')}: {(status.gpu.used / 2 ** 30).toFixed(1)} of {(status.gpu.total / 2 ** 30).toFixed(0)} GB in use</p>
              : status && <p className="bad">No NVIDIA GPU found. Analysis will be slow.</p>}
            {status?.on_gpu === false && status.gpu && <p className="bad">Models are running on the CPU. Run “visagefolio doctor”.</p>}
            <p>Photos never leave this computer.</p>
          </div>}
        </nav>
        <main id="main" tabIndex={-1} key={`${section}/${id ?? ''}`}>
          {offline && <p className="slab alert" role="alert">VisageFolio has stopped. Start it again with “uv run visagefolio”.</p>}
          {status && !status.ready && (
            <div className="slab">
              <strong>{status.faces ? 'Getting a better face model ready' : 'Getting the AI models ready'}</strong>
              <p>{setup ? `${setup.message || 'Starting'}. This happens once and downloads ${status.faces ? 'about 450 MB. You can keep using the app meanwhile' : 'about 1 GB'}.` : 'Setup did not finish.'}</p>
              {setup ? <progress value={setup.progress} /> : <button onClick={() => post('/setup').then(refresh)}>Try again</button>}
            </div>
          )}
          {!section || (section === 'vault' && !vault) ? <HomeView jobs={active} />
            : section === 'vault' ? <VaultView jobs={active} />
            : section === 'library' ? <LibraryView params={params} jobs={active} />
            : section === 'videos' ? <LibraryView videos params={params} jobs={active} />
            : section === 'collections' ? <CollectionsView jobs={active} />
            : section === 'places' ? <PlacesView jobs={active} />
            : section === 'tidy' ? <TidyView jobs={active} />
            : section === 'trash' ? <TrashView jobs={active} />
            : section === 'sort' ? <SortView status={status} jobs={active} />
            : section === 'activity' ? <ActivityView jobs={active} />
            : section === 'about' ? <AboutView />
            : section === 'settings' ? <SettingsView jobs={active} />
              : id ? <PersonView key={id} id={Number(id)} jobs={active} />
                : <PeopleView status={status} jobs={active} />}
        </main>
      </div>
      <div className="tray" aria-live="polite">
        {toast && <div key={toast.key} className={'toast' + (toast.bad ? ' bad' : '')} role={toast.bad ? 'alert' : 'status'}>
          <span>{toast.text}</span>{toast.undo && <button onClick={() => { post(`/batches/${toast.undo}/undo`).catch(e => notify(e.message, true)); setToast(null) }}>Undo</button>}<button className="icon" onClick={() => setToast(null)} aria-label="Dismiss">✕</button></div>}
      </div>
      <p className="unseen" role="status">{said}</p>
      {palette && <Palette onClose={() => setPalette(false)} />}
    </Ctx.Provider>
  )
}
