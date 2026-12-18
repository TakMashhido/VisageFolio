import { useState } from 'react'
import type { Bin, Job } from './api'
import { bytes, n, plural, post } from './api'
import { Empty, Erase, PhotoGrid, useAction, useApp, useData, type Pile } from './components'
import { Working } from './system'

/** Deleted photos, latest first, and those taken out of the app while their files stayed where they were. */
export function TrashView({ jobs }: { jobs: Job[] }) {
  const { status } = useApp()
  const { data: t } = useData<Bin>('/trash')
  const { run, busy } = useAction()
  const [asking, setAsking] = useState(false)
  const [pile, setPile] = useState<Pile>('trash')
  const working = busy || jobs.some(j => ['trash', 'restore', 'erase', 'clear'].includes(j.kind))
  const hidden = status?.hidden ?? 0
  if (!t) return <p className="quiet pad">Loading…</p>
  return (
    <>
      <header className="head"><h1>Trash</h1>
        {pile === 'trash' && t.total > 0 && <div className="actions"><button disabled={working} onClick={() => run(() => post('/trash/restore', { all: true }))}>Restore all</button>
          <button className="no" disabled={working} onClick={() => setAsking(true)}>Empty Trash</button></div>}
        {pile === 'hidden' && hidden > 0 && <button disabled={working} onClick={() => run(() => post('/photos/unhide', { all: true }), `Brought back ${plural(hidden, 'photo')}.`)}>Bring all back</button>}</header>
      <div className="tabs" role="group" aria-label="What was deleted">
        <button aria-pressed={pile === 'trash'} onClick={() => setPile('trash')}>Deleted files ({n(t.total)})</button>
        <button aria-pressed={pile === 'hidden'} onClick={() => setPile('hidden')}>Removed from the app ({n(hidden)})</button>
      </div>
      {pile === 'trash' && t.total > 0 && <p>{plural(t.total, 'photo')}, {bytes(t.bytes)}. They stay here until you restore them or delete them forever.</p>}
      {pile === 'hidden' && hidden > 0 && <p>The files of these photos are still in their folders. Scans skip them until you bring them back.</p>}
      <Working jobs={jobs} kinds={['trash', 'restore', 'erase', 'clear']} />
      <PhotoGrid key={pile} query={`state=${pile}`} ranked weigh bin={pile} empty={pile === 'trash' ? <Empty title="Trash is empty">
        Photos you delete wait here, so a mistake is easy to put right.</Empty> : <Empty title="Nothing removed from the app">
        When you delete a photo from the app only, it is listed here and its file is left alone.</Empty>} />
      {asking && <Erase what={plural(t.total, 'photo')} onClose={() => setAsking(false)} onDone={() => run(() => post('/trash/erase', { all: true }))} />}
    </>
  )
}
