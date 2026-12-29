import { useEffect, useMemo, useRef, useState } from 'react'
import { NewAlbum, MediaPicker, holds } from './albums'
import { bytes, day, del, full, get, n, patch, plural, post, things, thumb } from './api'
import type { Album, Facets, Folder, Found, HomeData, Job, Memory, Person, SearchState, Status, StoryData, TwinGroups, Twins } from './api'
import { Ask, Avatar, Delete, DELETE, Dialog, Empty, FolderPicker, hue, Icon, PhotoGrid, Pick, Strip, useAction, useApp, useData, useViewer } from './components'
import { Mascot } from './about'
import { Working } from './system'
import { HideAll, type Whole } from './vault'
import { History } from './views'

const MONTHS = Array.from({ length: 12 }, (_, i) => new Date(2024, i, 1).toLocaleDateString(undefined, { month: 'long' }))
const search = (q: string) => `/library?${new URLSearchParams({ q })}`

/** Collections keep one colour each, whatever order they are shown in. */
const tint = (name: string) => [...name].reduce((a, c) => (a * 31 + c.charCodeAt(0)) % 997, 7) % 8

// --- search ---------------------------------------------------------------------------------------

export function SearchBox({ value, big, onSearch }: { value: string; big?: boolean; onSearch: (q: string) => void }) {
  const [text, setText] = useState(value)
  useEffect(() => setText(value), [value])
  return (
    <form role="search" className={big ? 'find big' : 'find'} onSubmit={e => { e.preventDefault(); onSearch(text.trim()) }}>
      <Icon name="search" />
      <input type="text" aria-label="Search your photos" value={text} onChange={e => setText(e.target.value)} maxLength={300}
        placeholder="Describe a photo, name a person or a place, add a year" />
      {text && <button type="button" className="icon" aria-label="Clear search" onClick={() => { setText(''); if (value) onSearch('') }}>✕</button>}
      <button className="primary">Search</button>
    </form>
  )
}

/** Offers to read the text in photos, once smart search itself is ready. */
function TextSetup({ status, jobs }: { status: Status; jobs: Job[] }) {
  const { run, busy } = useAction()
  const s = status.text, first = status.search
  if (!first.ready || first.done < first.total || !s.total || (s.ready && (s.done >= s.total || !s.auto))) return null
  if (jobs.some(j => j.kind === 'words' || j.kind === 'read')) return null
  return (
    <section className="slab setup">
      <div>
        <h2>{s.ready ? `${plural(s.total - s.done, 'photo')} not read for text yet` : 'Find photos by the words in them'}</h2>
        <p>{s.ready ? 'Search cannot find the text in these until VisageFolio has read them.'
          : 'Search what screenshots, documents and signs say, then copy the text. It reads English, Hindi and most European languages. The model is a one-time 150 MB download.'}</p>
      </div>
      <button className="primary" disabled={busy} onClick={() => run(() => post('/text/start'))}>{s.ready ? 'Continue' : 'Read text in photos'}</button>
    </section>
  )
}

/** Offers to turn smart search on, or to finish what it started. */
function SearchSetup({ s, jobs }: { s: SearchState; jobs: Job[] }) {
  const { run, busy } = useAction()
  if (jobs.some(j => j.kind === 'read') || (s.ready && s.done >= s.total) || !s.total) return null
  return (
    <section className="slab setup">
      <div>
        <h2>{s.ready ? `${plural(s.total - s.done, 'photo')} not searchable yet` : 'Search by what a photo shows'}</h2>
        <p>{s.ready ? 'VisageFolio still has to look at these before search and collections can include them.'
          : 'Type “sunset at the beach” and find it. This also sorts your library into collections and finds similar photos. It downloads one 3.5 GB model, once, and then runs on your own graphics card.'}</p>
      </div>
      <button className="primary" disabled={busy} onClick={() => run(() => post('/search/start'))}>{s.ready ? 'Continue' : 'Turn on smart search'}</button>
    </section>
  )
}

// --- home -----------------------------------------------------------------------------------------

function MemoryCard({ m }: { m: Memory }) {
  const { play, viewer } = useViewer(m.items)
  const [cover, ...behind] = m.items
  return (
    <li>
      <button className="memory" onClick={() => play()}>
        <span className="pile">
          {behind.slice(0, 2).map(p => <img key={p.id} src={thumb(p.id)} alt="" />)}
          <img src={thumb(cover.id)} alt="" />
        </span>
        <strong>{plural(m.ago, 'year')} ago</strong>
        <span>{m.exact && cover.t ? day(cover.t) : `This week in ${m.year}`}</span>
      </button>
      {viewer}
    </li>
  )
}

export function HomeView({ jobs }: { jobs: Job[] }) {
  const { people, status, go } = useApp()
  const { data } = useData<HomeData>('/home')
  const { data: facets } = useData<Facets>('/facets')
  const { data: twins } = useData<Twins>('/twins')
  const found = people.filter(p => p.matched).sort((a, b) => Number(b.pinned) - Number(a.pinned) || (a.pinned ? 0 : b.matched - a.matched))
  const smart = !!status?.search.ready && status.search.done > 0
  const ideas = useMemo(() => {
    const who = found[0]?.name.split(' ')[0]
    const last = new Date().getFullYear() - 1
    return smart ? [who && `${who} smiling`, 'sunset over water', who && `${who} in ${last}`, 'birthday cake', 'people dancing', 'handwritten notes'].filter(Boolean) as string[]
      : found.slice(0, 4).map((p, i) => `${p.name.split(' ')[0]} in ${last - i % 2}`)
  }, [found[0]?.id, smart])
  if (status && !status.photos) return (
    <Empty title="Add the folder that holds your photos" action={<a className="button primary" href="#/library">Choose a folder</a>}>
      VisageFolio looks through it for faces, scenes and copies. Everything happens on this computer, and nothing is moved until you ask.</Empty>)
  return (
    <>
      <section className="hero">
        <div className="say">
        <h1>What are you looking for?</h1>
        <SearchBox big value="" onSearch={q => go(q ? search(q) : '/library')} />
        {ideas.length > 0 && <div className="ideas">{ideas.map(i => <a key={i} href={`#${search(i)}`}>{i}</a>)}</div>}
        </div>
        <div className="scene" aria-hidden>
          {data?.recent.filter(p => p.d === null && !p.error).slice(0, 3).map(p => <img key={p.id} src={thumb(p.id)} alt="" />)}
          <Mascot />
        </div>
      </section>
      {status && <SearchSetup s={status.search} jobs={jobs} />}
      {status && <TextSetup status={status} jobs={jobs} />}
      {!!data?.memories.length && <section>
        <h2>On this day</h2>
        <ul className="memories">{data.memories.map(m => <MemoryCard key={m.year} m={m} />)}</ul>
      </section>}
      {found.length > 0 && <section>
        <header className="head"><h2>People</h2><a className="link" href="#/people">See everyone</a></header>
        <ul className="pucks">{found.slice(0, 12).map(p => (
          <li key={p.id}><a href={`#/people/${p.id}`}><Avatar person={p.id} id={p.cover} name={p.name} /><strong>{p.name}</strong><span>{n(p.matched)}</span></a></li>))}</ul>
      </section>}
      {!!facets?.tags.length && <section>
        <header className="head"><h2>Collections</h2><a className="link" href="#/collections">See all {facets.tags.length}</a></header>
        <Mosaics tiles={facets.tags.slice(0, 8).map(t => ({ ...t, query: `tag=${encodeURIComponent(t.name)}` }))} />
      </section>}
      {!!data?.recent.length && <section><h2>Best of your latest photos</h2><Strip items={data.recent} /></section>}
      {twins && !!status?.photos && (twins.low.extra + twins.copy.extra > 0 || !twins.at) && <a className="nudge" href="#/tidy">
        <strong>{twins.at ? `${plural(twins.low.extra + twins.copy.extra, 'extra copy', 'extra copies')} take up ${bytes(twins.low.bytes + twins.copy.bytes)}` : 'Find photos you have saved more than once'}</strong>
        <span>{twins.at ? 'See them and clean up' : 'Check for duplicates'}</span></a>}
    </>
  )
}

export interface TileOf { name: string; count: number; covers: number[]; query: string; videos?: number; note?: string; icon?: 'heart' | 'album' | 'play'; kind?: Whole['kind']; trip?: boolean }

/** Cards that open part of the library. While the vault is open, each one can go into it as a whole. */
export function Mosaics({ tiles }: { tiles: TileOf[] }) {
  return (
    <ul className="mosaics">{tiles.map(t => (
      <li key={t.query}><a className={`p${tint(t.name)}`} href={`#/library?${t.query}${t.trip ? `&trip=${encodeURIComponent(t.name)}` : ''}`}>
        <span className={`mosaic of${Math.min(t.covers.length, 4)}`}>{t.covers.slice(0, 4).map(c => <img key={c} src={thumb(c)} alt="" loading="lazy" />)}
          {!t.covers.length && <Icon name={t.icon ?? 'album'} />}</span>
        <strong>{t.name}</strong><span>{t.note && <>{t.note}<br /></>}{t.count ? things(t.count, t.videos) : 'Empty'}</span></a>
        {t.count > 0 && <HideAll corner name={t.name} query={t.query} kind={t.kind} />}</li>))}</ul>
  )
}
const albumTile = (a: Album): TileOf => ({ ...a, query: `album=${a.id}`, kind: 'album', icon: a.kind === 'video' ? 'play' : 'album' })

// --- library --------------------------------------------------------------------------------------

export function LibraryView({ params: asked, jobs, videos }: { params: URLSearchParams; jobs: Job[]; videos?: boolean }) {
  const { people, status, go } = useApp()
  const { data: folders } = useData<Folder[]>('/folders')
  const { data: facets } = useData<Facets>('/facets')
  const { run } = useAction()
  const [dialog, setDialog] = useState<'pick' | 'rename' | 'remove' | 'new' | 'fill' | null>(null)
  const params = useMemo(() => { const q = new URLSearchParams(asked); if (videos) q.set('media', 'video'); return q }, [asked, videos])
  const base = videos ? '/videos' : '/library'
  const [info, setInfo] = useState<Found | null>(null)
  const p = (k: string) => params.get(k) ?? ''
  const chosen = params.getAll('person').map(Number)
  const set = (changes: Record<string, string | string[]>) => {
    const next = new URLSearchParams(asked)
    for (const [k, v] of Object.entries(changes)) {
      next.delete(k)
      for (const x of Array.isArray(v) ? v : [v]) if (x) next.append(k, x)
    }
    go(`${base}${next.size ? '?' + next : ''}`)
  }
  const album = facets?.albums.find(a => String(a.id) === p('album'))
  const query = (() => { const q = new URLSearchParams(params); q.delete('trip'); return q.toString() })()
  const spots = facets?.places ?? []
  const wide = (key: 'region' | 'country') => [...spots.reduce((m, x) => { const k = x[`${key}_key`]; if (k && x[key]) m.set(k, [x[key], (m.get(k)?.[1] ?? 0) + x.count]); return m }, new Map<string, [string, number]>())]
    .sort((a, b) => b[1][1] - a[1][1]).map(([k, [name, c]]) => [k, `${name} (${n(c)})`] as [string, string])
  const spot = spots.find(x => [x.key, x.region_key, x.country_key].includes(p('place')))
  const here = spot && (spot.key === p('place') ? spot.name : spot.region_key === p('place') ? spot.region : spot.country)
  const said = p('q') ? info?.understood : null
  const ranked = ['best', 'long'].includes(p('sort')) || (!!said?.text && !['new', 'old'].includes(p('sort')))
  const none = folders && !folders.length
  const plain = !asked.size                              // nothing chosen yet, so the page is the whole library or all videos
  const clips = p('media') === 'video' || album?.kind === 'video'
  const who = chosen.map(id => people.find(x => x.id === id)?.name).filter(Boolean).join(' and ')
  const title = album?.name || p('trip') || p('tag') || here || (p('fav') ? 'Favourites' : clips ? 'Videos' : 'Library')
  // Words find loose matches as well, so a search never offers to lock everything away.
  const lot = !p('q') && !p('state') && (videos || !plain) && info?.total ? query : null
  const films = videos && plain ? facets?.albums.filter(a => a.kind === 'video') ?? [] : []

  if (none) return (
    <>
      <header className="head"><h1>Library</h1></header>
      <Empty title="Add the folder that holds your photos"
        action={<button className="primary" disabled={!status?.ready} onClick={() => setDialog('pick')}>Add photo folder</button>}>
        VisageFolio looks through it and every folder inside it. Nothing is moved until you ask.</Empty>
      {dialog === 'pick' && <FolderPicker title="Add a photo folder" action="Add this folder" onClose={() => setDialog(null)}
        onPick={path => { setDialog(null); run(() => post('/folders', { path })) }} />}
    </>)
  return (
    <>
      <header className="head">
        <div><h1>{title}</h1>{videos && plain && !!facets?.videos.count && <p className="quiet">{plural(facets.videos.count, 'video')}, {bytes(facets.videos.bytes)}</p>}</div>
        <div className="actions">
          {album && <button className="primary" onClick={() => setDialog('fill')}><Icon name="plus" />Add {holds(album.kind)}</button>}
          {album && <><button onClick={() => setDialog('rename')}>Rename album</button><button onClick={() => setDialog('remove')}>Delete album</button></>}
          {videos && plain && <button className="primary" onClick={() => setDialog('new')}><Icon name="plus" />New video album</button>}
          {lot && <HideAll name={album || !who ? title : who} query={lot} kind={album ? 'album' : chosen.length === 1 && asked.size === 1 ? 'person' : undefined} />}
          {!videos && plain && <a className="button" href="#/settings">Photo folders</a>}
        </div>
      </header>
      {films.length > 0 && <section><h2>Your video albums</h2><Mosaics tiles={films.map(albumTile)} /></section>}
      <div className="filters">
        <SearchBox value={p('q')} onSearch={q => set({ q })} />
        <div className="picks">
          <Pick label="Person" value="" onChange={v => set({ person: [...chosen.map(String), v] })}
            options={[['', chosen.length ? 'Add a person' : 'Anyone'], ...people.filter(x => x.matched && !chosen.includes(x.id)).map(x => [String(x.id), x.name] as [string, string])]} />
          {chosen.length > 0 && <Pick label="Who else" value={p('company')} onChange={v => set({ company: v })} options={[['', 'Alone or not'], ['alone', 'Alone'], ['together', 'With others']]} />}
          {!!facets?.tags.length && <Pick label="Collection" value={p('tag')} onChange={v => set({ tag: v })}
            options={[['', 'Any collection'], ...facets.tags.map(t => [t.name, `${t.name} (${n(t.count)})`] as [string, string])]} />}
          {spots.length > 0 && <Pick label="Place" value={p('place')} onChange={v => set({ place: v })} options={[['', 'Any place']]}
            groups={[['Towns', spots.slice(0, 60).map(x => [x.key, `${x.name} (${n(x.count)})`] as [string, string])], ['Regions', wide('region')], ['Countries', wide('country')]]} />}
          {p('since') && <button className="on" onClick={() => set({ since: '', until: '', trip: '' })}>{p('trip') || 'Trip'} only <span aria-hidden>✕</span></button>}
          <Pick label="Year" value={p('year')} onChange={v => set({ year: v, ...(v ? {} : { month: '' }) })}
            options={[['', 'Any year'], ...(facets?.years ?? []).map(y => [String(y.year), `${y.year} (${n(y.count)})`] as [string, string])]} />
          {p('year') && <Pick label="Month" value={p('month')} onChange={v => set({ month: v })} options={[['', 'Any month'], ...MONTHS.map((m, i) => [String(i + 1), m] as [string, string])]} />}
          {!!status?.videos && !videos && <Pick label="Kind" value={p('media')} onChange={v => set({ media: v })}
            options={[['', 'Photos and videos'], ['photo', 'Photos only'], ['video', `Videos only (${n(status.videos)})`]]} />}
          <Pick label="Faces" value={p('state')} onChange={v => set({ state: v })}
            options={[['', 'Any faces'], ['unnamed', 'Unnamed faces'], ...(status?.unreadable ? [['error', `Unreadable (${n(status.unreadable)})`] as [string, string]] : [])]} />
          <Pick label="Order" value={p('sort')} onChange={v => set({ sort: v })}
            options={[['', p('q') ? 'Best match' : 'Newest first'], ...(p('q') ? [['new', 'Newest first'] as [string, string]] : []), ['old', 'Oldest first'],
              ...(p('q') ? [] : [['best', 'Best looking'] as [string, string]]), ...(clips ? [['long', 'Longest first'] as [string, string]] : [])]} />
          <button className={p('fav') ? 'loved' : ''} aria-pressed={!!p('fav')} onClick={() => set({ fav: p('fav') ? '' : 'true' })}><Icon name="heart" />Favourites</button>
        </div>
        {(chosen.length > 0 || said || !plain) && <div className="said">
          {chosen.map(id => people.find(x => x.id === id)).filter((x): x is Person => !!x).map(x => (
            <button key={x.id} className={`token ${hue(x.id)}`} onClick={() => set({ person: chosen.filter(c => c !== x.id).map(String) })} aria-label={`Remove ${x.name}`}>
              <Avatar person={x.id} id={x.cover} name={x.name} />{x.name}<span aria-hidden>✕</span></button>))}
          {chosen.length > 1 && <button onClick={() => set({ any_of: p('any_of') ? '' : 'true' })}>{p('any_of') ? 'Any of them' : 'All of them together'}</button>}
          {said && <span>{[said.people.length > 0 && `Photos of ${said.people.map(x => x.name).join(' and ')}`, said.place && `taken in ${said.place.name}`, said.when && `from ${said.when}`,
            said.fav && 'in your favourites', said.text && `${p('inside') ? 'with the words' : 'showing'} “${said.text}”`].filter(Boolean).join(', ').replace(/^./, c => c.toUpperCase())}</span>}
          {info && <span className="quiet">{info.close === false && info.total ? 'Nothing matches closely. These are the nearest.' : plural(info.total, clips ? 'video' : 'photo')}</span>}
          {said?.text && !!(info?.inside || p('inside')) && <button aria-pressed={!!p('inside')} onClick={() => set({ inside: p('inside') ? '' : 'true' })}>
            {p('inside') ? 'Show all matches' : `Only photos with these words written in them (${n(info!.inside!)})`}</button>}
        </div>}
      </div>
      {said?.text && status && <SearchSetup s={status.search} jobs={jobs} />}
      {said?.text && status && <TextSetup status={status} jobs={jobs} />}
      <PhotoGrid key={query} noun={clips ? 'video' : 'photo'} query={query} ranked={ranked} album={album?.id} onFound={setInfo}
        person={chosen.length === 1 ? people.find(x => x.id === chosen[0]) : undefined}
        empty={album && asked.size === 1 ? <Empty title={`${album.name} is empty`} action={<button className="primary" onClick={() => setDialog('fill')}>Choose {holds(album.kind)}</button>}>
          Pick what belongs here. The files stay in their folders; an album only keeps track of them.</Empty>
          : !plain ? <Empty title="Nothing matches" action={<a className="button" href={`#${base}`}>Show {videos ? 'all videos' : 'everything'}</a>}>
          Try fewer filters or other words.</Empty> : videos ? <Empty title="No videos yet">Videos in your photo folders appear here once they have been scanned. You can turn videos on under Settings.</Empty> : <Empty title="No photos here yet">Photos appear as they are analysed.</Empty>} />
      {dialog === 'rename' && album && <Ask title="Rename album" action="Save name" initial={album.name} onClose={() => setDialog(null)}
        onDone={name => run(() => patch(`/albums/${album.id}`, { name }))} />}
      {dialog === 'fill' && album && <MediaPicker album={album} onClose={() => setDialog(null)} />}
      {dialog === 'new' && <NewAlbum kind="video" onClose={() => setDialog(null)} />}
      {dialog === 'remove' && album && <Ask title={`Delete ${album.name}?`} action="Delete album" danger onClose={() => setDialog(null)}
        onDone={() => run(async () => { await del(`/albums/${album.id}`); go('/collections') })}>
        Only the album goes. {album.count ? `${things(album.count, album.videos).replace(/^./, c => c.toUpperCase())} stay in your library.` : 'It is empty.'}</Ask>}
    </>
  )
}

// --- collections ----------------------------------------------------------------------------------

export function CollectionsView({ jobs }: { jobs: Job[] }) {
  const { status } = useApp()
  const { data } = useData<Facets>('/facets')
  const [making, setMaking] = useState(false)
  return (
    <>
      <header className="head"><h1>Collections</h1><div className="actions"><button className="primary" onClick={() => setMaking(true)}><Icon name="plus" />New album</button></div></header>
      {status && <SearchSetup s={status.search} jobs={jobs} />}
      <section>
        <h2>Your albums</h2>
        {data && !data.albums.length && !data.favourites
          ? <p className="quiet">Make an album for photos, videos or both, and choose what goes in. The heart on a photo keeps it here as a favourite.</p>
          : data && <Mosaics tiles={[
            ...(data.favourites ? [{ name: 'Favourites', count: data.favourites, covers: [], icon: 'heart' as const, query: 'fav=true' }] : []),
            ...data.albums.map(albumTile)]} />}
      </section>
      {!!data?.tags.length && <section>
        <h2>Sorted by what they show</h2>
        <Mosaics tiles={data.tags.map(t => ({ ...t, query: `tag=${encodeURIComponent(t.name)}` }))} />
      </section>}
      {making && <NewAlbum onClose={() => setMaking(false)} />}
    </>
  )
}

// --- tidying up -----------------------------------------------------------------------------------

type Tidy = 'low' | 'copy' | 'alike' | 'blurry' | 'large' | 'tiny'

export function TidyView({ jobs }: { jobs: Job[] }) {
  const { data: t } = useData<Twins>('/twins')
  const [kind, setKind] = useState<Tidy>('low')
  const [found, setFound] = useState<Found | null>(null)
  const pile = kind === 'blurry' || kind === 'large' || kind === 'tiny'
  const { status } = useApp()
  const [asking, setAsking] = useState<'aside' | 'delete' | null>(null)
  const [shown, setShown] = useState(20)
  const { data } = useData<TwinGroups>(t?.at && !pile ? `/twins/${kind}?limit=${Math.min(shown, 100)}` : null)
  const { run, busy } = useAction()
  const working = busy || jobs.some(j => ['twins', 'aside', 'clear', 'trash', 'erase'].includes(j.kind))
  const look = () => run(() => post('/twins/find'))
  const show = (k: Tidy) => { setKind(k); setShown(20); setFound(null) }
  if (!t) return <p className="quiet pad">Loading…</p>
  const what = kind === 'low' ? plural(t.low.extra, 'lower-quality copy', 'lower-quality copies') : kind === 'tiny' ? plural(status?.tiny ?? 0, 'tiny image') : plural(t.copy.extra, 'exact copy', 'exact copies')
  return (
    <>
      <header className="head"><h1>Tidy up</h1>
        {t.at && !pile && <button disabled={working} onClick={look}>Check again</button>}</header>
      <Working jobs={jobs} kinds={['twins', 'clear', 'aside', 'trash', 'erase', 'undo']} />
      <div className="tabs" role="group" aria-label="What to tidy">
        <button aria-pressed={kind === 'low'} onClick={() => show('low')}>Lower-quality copies{t.at ? ` (${n(t.low.extra)})` : ''}</button>
        <button aria-pressed={kind === 'copy'} onClick={() => show('copy')}>Exact copies{t.at ? ` (${n(t.copy.extra)})` : ''}</button>
        <button aria-pressed={kind === 'alike'} onClick={() => show('alike')}>Look-alikes{t.at ? ` (${n(t.alike.extra)})` : ''}</button>
        <button aria-pressed={kind === 'blurry'} onClick={() => show('blurry')}>Blurry photos</button>
        <button aria-pressed={kind === 'large'} onClick={() => show('large')}>Largest files</button>
        {!!status?.tiny && <button aria-pressed={kind === 'tiny'} onClick={() => show('tiny')}>Tiny images ({n(status.tiny)})</button>}
      </div>
      {pile ? <>
        <p>{kind === 'blurry' ? 'Nothing in these photos has a sharp edge, blurriest first. Some may be blurred on purpose, so look before you choose.'
          : kind === 'large' ? 'Photos and videos over 20 MB, largest first.'
          : 'Images of 64 pixels or less, such as icons and fragments. They are left out of your library, search and counts.'} {found && found.total > 0 && `${n(found.total)} in all. Select any to delete them or set them aside.`}</p>
        {kind === 'tiny' && found && found.total > 0 && <div className="row">
          <button className="no" disabled={working} onClick={() => setAsking('delete')}>Delete all tiny images</button>
          <button disabled={working} onClick={() => setAsking('aside')}>Set all aside</button></div>}
        <PhotoGrid key={kind} query={`pile=${kind}`} ranked weigh={kind === 'large'} onFound={setFound}
          empty={<Empty title={kind === 'blurry' ? 'No blurry photos' : kind === 'large' ? 'No large files' : 'No tiny images'}>{kind === 'blurry'
            ? 'Sharpness is measured by smart search. Turn it on under Home if you have not yet.' : kind === 'large' ? 'Nothing in your library is over 20 MB.' : 'They have all been dealt with.'}</Empty>} />
        <History mode="aside" /></>
      : !t.at ? <Empty title="Find photos you saved more than once" action={<button className="primary" disabled={working} onClick={look}>{working ? 'Checking…' : 'Check for duplicates'}</button>}>
        VisageFolio finds small or heavily compressed copies of a better photo, files that are exactly the same, and shots that look nearly the same. You decide what happens to them.</Empty> : <>
        {kind === 'low' && t.low.extra > 0 && <section className="slab">
          <h2>{what}, {bytes(t.low.bytes)}</h2>
          <p>Each one is smaller or more compressed than another file of the same picture. The best version is marked “Keep” and stays. Click a copy if you want to keep it too.</p>
          <button className="no" disabled={working} onClick={() => setAsking('delete')}><Icon name="trash" />Delete all lower-quality copies</button>
        </section>}
        {kind === 'copy' && t.copy.extra > 0 && <section className="slab">
          <h2>{what}, {bytes(t.copy.bytes)}</h2>
          <p>Each group below is one photo saved several times, byte for byte. The one marked “Keep” stays where it is.</p>
          <div className="row"><button className="no" disabled={working} onClick={() => setAsking('delete')}><Icon name="trash" />Delete all exact copies</button>
            <button disabled={working} onClick={() => setAsking('aside')}>Set all aside</button></div>
        </section>}
        {kind === 'alike' && t.alike.extra > 0 && <p>Shots taken moments apart. These are different photos, so look before you delete. The best one is marked “Keep”. Click a photo to change that.</p>}
        {data && !data.total && <Empty title={kind === 'copy' ? 'No exact copies' : kind === 'low' ? 'No lower-quality copies' : 'No look-alikes'}>
          {kind === 'copy' ? 'Every photo in your library is a different file.' : 'Nothing here is a smaller or more compressed version of another photo. This check needs smart search, which you can turn on under Home. If you added photos or updated the app since, click Check again.'}</Empty>}
        {!!data?.groups.length && <div className="twinlist">{data.groups.map(g =>
          <TwinGroup key={`${kind}${g.id}-${g.photos.length}`} g={g} kind={kind} disabled={working} />)}</div>}
        {data && data.groups.length < Math.min(data.total, 100) && <button className="more" onClick={() => setShown(s => s + 20)}>Show more groups</button>}
        {data && data.total > 100 && shown >= 100 && <p className="quiet">These are the 100 largest of {n(data.total)} groups. More appear as you deal with them.</p>}
        <History mode="aside" />
      </>}
      {asking === 'delete' && <Delete what={what} onClose={() => setAsking(null)} onDone={how => run(() => post('/twins/clear', { kind, how }))}>
        {kind === 'tiny' ? undefined : 'Every file is checked once more against the photo that stays. Favourites, albums, names and dates pass to that photo.'}</Delete>}
      {asking === 'aside' && kind === 'tiny' && <Ask title={`Set ${what} aside?`} action="Set them aside" onClose={() => setAsking(null)}
        onDone={() => run(() => post('/tiny/aside'))}>
        They move to {t.folder}. Nothing is erased, and you can put them back from this page.</Ask>}
      {asking === 'aside' && kind !== 'tiny' && <Ask title={`Set ${what} aside?`} action="Set copies aside" onClose={() => setAsking(null)}
        onDone={() => run(() => post('/twins/aside'))}>
        Each copy is compared with the photo that stays, byte for byte, then moved to {t.folder}. Nothing is erased. You can put everything
        back from this page, or empty that folder yourself to free the space.</Ask>}
    </>
  )
}

function TwinGroup({ g, kind, disabled }: { g: TwinGroups['groups'][number]; kind: 'low' | 'copy' | 'alike'; disabled: boolean }) {
  const { run } = useAction()
  const { notify } = useApp()
  const [keep, setKeep] = useState<ReadonlySet<number>>(new Set(g.photos.filter(p => p.keep).map(p => p.id)))
  const [asking, setAsking] = useState(false)
  const best = g.photos[0].id
  const pick = kind !== 'copy'
  const leaving = g.photos.filter(p => !keep.has(p.id))
  const toggle = (id: number) => {
    if (kind === 'low' && id === best) return                       // the others were judged against this one
    const k = new Set(keep)
    if (!k.delete(id)) k.add(id)
    if (!k.size) return
    setKeep(k)
    if (kind === 'low') post('/twins/spare', { id, keep: k.has(id) }).catch(e => { setKeep(keep); notify(e.message, true) })
  }
  const ids = leaving.map(p => p.id)
  return (
    <section className="twins">
      <ul>{g.photos.map(p => {
        const kept = keep.has(p.id)
        const inner = <><img src={thumb(p.id)} alt="" loading="lazy" /><b>{kept ? 'Keep' : kind === 'copy' ? 'Copy' : kind === 'low' ? 'Lower quality' : 'Delete'}</b></>
        return <li key={p.id} className={kept ? 'kept' : ''}>
          {pick && !(kind === 'low' && p.id === best) ? <button onClick={() => toggle(p.id)} aria-pressed={kept} aria-label={`Keep ${p.name}`}>{inner}</button> : <span className="still">{inner}</span>}
          <span className="path" title={p.path}>{p.name}</span><span className="quiet">{n(p.w)} × {n(p.h)}, {bytes(p.size)}</span></li>
      })}</ul>
      {pick && <div className="row"><button disabled={disabled || !leaving.length} onClick={() => setAsking(true)}><Icon name="trash" />
        {leaving.length ? `Delete ${leaving.length}` : 'Keeping all'}</button>
        {kind === 'alike' && leaving.length > 0 && <button disabled={disabled} onClick={() => run(() => post('/photos/aside', { ids }))}>Set {leaving.length} aside</button>}</div>}
      {asking && <Delete what={plural(leaving.length, 'photo')} onClose={() => setAsking(false)}
        onDone={how => run(() => kind === 'low' ? post('/twins/clear', { kind, how, ids }) : post(DELETE[how], { ids }))} />}
    </section>
  )
}

// --- one person's story ---------------------------------------------------------------------------

function Columns({ s, person }: { s: StoryData; person: number }) {
  const { go } = useApp()
  const [hover, setHover] = useState<number | null>(null)
  const { bars, yearly } = useMemo(() => {
    const years = [...new Set(s.months.map(m => m.month.slice(0, 4)))]
    if (!years.length) return { bars: [], yearly: true }
    if (Number(years.at(-1)) - Number(years[0]) > 3) {
      const to = Number(years.at(-1)), from = Math.max(Number(years[0]), to - 59)
      return { yearly: true, bars: Array.from({ length: to - from + 1 }, (_, i) => {
        const y = String(from + i)
        return { label: y, name: y, year: y, month: '', count: s.months.filter(m => m.month.startsWith(y)).reduce((a, m) => a + m.count, 0) }
      }) }
    }
    const count = new Map(s.months.map(m => [m.month, m.count]))
    const [y0, m0] = s.months[0].month.split('-').map(Number), [y1, m1] = s.months.at(-1)!.month.split('-').map(Number)
    return { yearly: false, bars: Array.from({ length: (y1 - y0) * 12 + m1 - m0 + 1 }, (_, i) => {
      const d = new Date(y0, m0 - 1 + i, 1), key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}`
      return { label: d.getMonth() === 0 || i === 0 ? String(d.getFullYear()) : '', name: d.toLocaleDateString(undefined, { month: 'long', year: 'numeric' }),
        year: String(d.getFullYear()), month: String(d.getMonth() + 1), count: count.get(key) ?? 0 }
    }) }
  }, [s])
  if (!bars.length) return null
  const top = Math.max(...bars.map(b => b.count))
  const peak = bars.findIndex(b => b.count === top)
  const every = Math.ceil(bars.length / 14)
  return (
    <>
      <div className="columns" onMouseLeave={() => setHover(null)}>
        {bars.map((b, i) => (
          <button key={b.name} disabled={!b.count} onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)}
            onClick={() => go(`/library?${new URLSearchParams({ person: String(person), year: b.year, ...(b.month && { month: b.month }) })}`)}
            aria-label={`${b.name}: ${plural(b.count, 'photo')}`}>
            <span className="room-for-col"><span className="col" style={{ height: `${b.count ? Math.max((b.count / top) * 100, 1.5) : 0}%` }}>
              {hover === null && i === peak && <span className="value">{n(b.count)}</span>}
              {hover === i && b.count > 0 && <span className={`value tip${i < bars.length * 0.1 ? ' first' : i > bars.length * 0.9 ? ' last' : ''}`}>{b.name}<b>{n(b.count)}</b></span>}</span></span>
            <span className="year">{yearly ? (i % every === 0 ? b.label : '') : b.label}</span>
          </button>))}
      </div>
      <details><summary>Show as a table</summary>
        <div className="scroll"><table><thead><tr><th>{yearly ? 'Year' : 'Month'}</th><th>Photos</th></tr></thead>
          <tbody>{bars.filter(b => b.count).map(b => <tr key={b.name}><td>{b.name}</td><td>{n(b.count)}</td></tr>)}</tbody></table></div></details>
    </>
  )
}

export function Story({ p }: { p: Person }) {
  const { people } = useApp()
  const { data: s } = useData<StoryData>(`/people/${p.id}/story`)
  const all = useMemo(() => (s ? [...s.first, ...s.best, ...s.latest].filter((x, i, a) => a.findIndex(y => y.id === x.id) === i) : []), [s])
  const { open, play, viewer } = useViewer(all)
  if (!s) return <p className="quiet pad">Loading…</p>
  const [first, latest] = [s.first[0], s.latest[0]]
  if (!first) return <Empty title={`No photos of ${p.name} yet`}>Their story appears here once photos have been found.</Empty>
  return (
    <div className={`story ${hue(p.id)}`}>
      {first.id !== latest.id && <section className="then">
        {([['First photo', first], ['Latest photo', latest]] as const).map(([title, x]) => (
          <button key={title} onClick={() => open(x.id)}><img src={full(x.id)} alt="" /><strong>{title}</strong><span>{x.t ? day(x.t) : 'No date'}</span></button>))}
      </section>}
      <section className="slab"><h2>{plural(s.total, 'photo')} over time</h2><Columns s={s} person={p.id} /></section>
      <div className="pair">
        <section className="slab"><h2>Often seen with</h2>
          {s.together.length ? <ul className="rank">{s.together.map(t => {
            const who = people.find(x => x.id === t.id)
            return <li key={t.id}><a href={`#/library?person=${p.id}&person=${t.id}`}><Avatar person={t.id} id={who?.cover ?? null} name={t.name} /><b>{t.name}</b><span>{n(t.count)}</span></a></li>
          })}</ul> : <p className="quiet">Name more people to see who appears beside {p.name}.</p>}
          <a className="link" href={`#/library?person=${p.id}&company=alone`}>{plural(s.alone, 'photo')} alone</a></section>
        {s.places.length > 0 && <section className="slab"><h2>Mostly in</h2>
          <ul className="rank">{s.places.slice(0, 6).map(t => <li key={t.name}><a href={`#/library?person=${p.id}&tag=${encodeURIComponent(t.name)}`}><b>{t.name}</b><span>{n(t.count)}</span></a></li>)}</ul></section>}
      </div>
      {s.best.length > 0 && <section><header className="head"><h2>Best photos of {p.name}</h2><button onClick={() => play()}><Icon name="play" />Play slideshow</button></header>
        <Strip items={s.best} /></section>}
      {viewer}
    </div>
  )
}

// --- jump anywhere --------------------------------------------------------------------------------

export function Palette({ onClose }: { onClose: () => void }) {
  const { people, go, refresh, notify } = useApp()
  const [facets, setFacets] = useState<Facets | null>(null)
  const [text, setText] = useState('')
  const [at, setAt] = useState(0)
  const list = useRef<HTMLUListElement>(null)
  useEffect(() => { get<Facets>('/facets').then(setFacets, () => {}) }, [])
  const act = (url: string) => () => { post(url).then(refresh, e => notify(e.message, true)) }
  const to = (h: string) => () => go(h)
  const q = text.trim().toLowerCase()
  const all: { key: string; name: string; hint: string; person?: Person; run: () => void }[] = [
    ...(q ? [{ key: 'q', name: `Search photos for “${text.trim()}”`, hint: '', run: to(search(text.trim())) }] : []),
    ...[
      ...people.map(p => ({ key: `p${p.id}`, name: p.name, hint: 'Person', person: p, run: to(`/people/${p.id}`) })),
      ...(facets?.albums ?? []).map(a => ({ key: `a${a.id}`, name: a.name, hint: 'Album', run: to(`/library?album=${a.id}`) })),
      ...(facets?.tags ?? []).map(t => ({ key: `t${t.name}`, name: t.name, hint: 'Collection', run: to(`/library?tag=${encodeURIComponent(t.name)}`) })),
      ...([['Home', '/'], ['Library', '/library'], ['Videos', '/videos'], ['Collections', '/collections'], ['Places', '/places'], ['People', '/people'], ['Tidy up', '/tidy'], ['Sort into folders', '/sort'], ['Trash', '/trash'], ['Activity', '/activity'], ['Settings', '/settings'], ['About', '/about'],
        ['Favourites', '/library?fav=true'], ['Unnamed faces', '/library?state=unnamed']] as const).map(([name, h]) => ({ key: h, name, hint: 'Page', run: to(h) })),
      { key: 'scan', name: 'Scan for new photos', hint: 'Action', run: act('/scan') },
      { key: 'twins', name: 'Check for duplicates', hint: 'Action', run: act('/twins/find') },
    ].filter(x => !q || x.name.toLowerCase().includes(q)).slice(0, 12)]
  const choose = (i: number) => { const x = all[i]; if (x) { onClose(); x.run() } }
  useEffect(() => setAt(0), [text])
  useEffect(() => { list.current?.children[at]?.scrollIntoView({ block: 'nearest' }) }, [at])
  return (
    <Dialog title="Find anything" onClose={onClose}>
      <div className="palette" onKeyDown={e => {
        if (e.key === 'ArrowDown') { e.preventDefault(); setAt(i => Math.min(i + 1, all.length - 1)) }
        if (e.key === 'ArrowUp') { e.preventDefault(); setAt(i => Math.max(i - 1, 0)) }
        if (e.key === 'Enter') { e.preventDefault(); choose(at) }
      }}>
        <input type="text" autoFocus role="combobox" aria-expanded aria-controls="found" aria-activedescendant={all[at] && `f${at}`} aria-label="Search photos, people, albums and pages"
          value={text} onChange={e => setText(e.target.value)} placeholder="Photos, people, albums, pages" />
        <ul id="found" role="listbox" aria-label="Results" ref={list}>{all.map((x, i) => (
          <li key={x.key} id={`f${i}`} role="option" aria-selected={i === at} onMouseMove={() => setAt(i)} onClick={() => choose(i)}>
            {x.person && <Avatar person={x.person.id} id={x.person.cover} name={x.name} />}<b>{x.name}</b><span className="quiet">{x.hint}</span></li>))}</ul>
      </div>
    </Dialog>
  )
}
