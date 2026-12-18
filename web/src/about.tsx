import { useEffect, useRef } from 'react'
import { n } from './api'
import { useApp } from './components'
import { ICON, Tile } from './icons'

/** The face in the folder. It looks towards the pointer. */
export function Mascot() {
  const ref = useRef<SVGSVGElement>(null)
  useEffect(() => {
    let frame = 0
    const look = (e: PointerEvent) => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => {
        const r = ref.current?.getBoundingClientRect()
        if (!r?.width) return
        const x = e.clientX - r.left - r.width / 2, y = e.clientY - r.top - r.height * 0.44
        const far = Math.max(Math.hypot(x, y), 160)
        ref.current!.style.setProperty('--gx', (x / far).toFixed(2))
        ref.current!.style.setProperty('--gy', (y / far).toFixed(2))
      })
    }
    addEventListener('pointermove', look, { passive: true })
    return () => { removeEventListener('pointermove', look); cancelAnimationFrame(frame) }
  }, [])
  const shine = { fill: 'none', stroke: '#fff', strokeWidth: 5, strokeLinecap: 'round' } as const
  return (
    <svg ref={ref} className="mascot" viewBox="0 0 128 118" aria-hidden>
      <defs>
        <linearGradient id="m-back" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#5b93ff" /><stop offset="1" stopColor="#1f55d8" /></linearGradient>
        <linearGradient id="m-front" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#a9cdff" /><stop offset="1" stopColor="#6fa6fb" /></linearGradient>
        <radialGradient id="m-head" cx=".38" cy=".3" r=".8"><stop offset="0" stopColor="#ffd9bd" /><stop offset=".6" stopColor="#ffb08c" /><stop offset="1" stopColor="#f58a69" /></radialGradient>
      </defs>
      <path d="M10 38c0-12 8-20 20-20h17c6 0 10 2 13 6l4 5c2 3 5 4 9 4h25c12 0 20 8 20 20v38c0 14-8 22-22 22H32c-14 0-22-8-22-22z" fill="url(#m-back)" />
      <path d="M22 28c4-4 9-4 14-4h9" {...shine} strokeOpacity=".55" />
      <g className="head">
        <circle cx="64" cy="56" r="29" fill="url(#m-head)" />
        <path d="M46 46c4-7 10-11 17-11" {...shine} strokeOpacity=".7" />
        <g className="gaze">
          <g className="eyes"><ellipse cx="54" cy="56" rx="3.600" ry="4.600" fill="#14265f" /><ellipse cx="74" cy="56" rx="3.600" ry="4.600" fill="#14265f" /></g>
          <path d="M55 66c5 6 13 6 18 0" fill="none" stroke="#14265f" strokeWidth="4" strokeLinecap="round" />
        </g>
      </g>
      <path d="M10 82c0-7 5-11 12-11h84c7 0 12 4 12 11v9c0 14-8 22-22 22H32c-14 0-22-8-22-22z" fill="url(#m-front)" />
      <path d="M21 81c1-2 3-3 6-3h62" {...shine} strokeOpacity=".75" />
    </svg>
  )
}

const CAN = [
  ['p0', ICON.people, '/people', 'Learns a face', 'Give it a name and a few photos. It finds that person everywhere, in videos too.'],
  ['p1', ICON.sort, '/sort', 'Files their photos', 'Moves or copies them into a folder of their own. You see a preview first and can undo it.'],
  ['p3', ICON.library, '/library', 'Finds what you describe', 'Search for “sunset at the beach”, or for words written in a photo.'],
  ['p2', ICON.collections, '/collections', 'Groups your library', 'Collections, albums and memories from this day in earlier years.'],
  ['p7', ICON.tidy, '/tidy', 'Tidies up', 'Finds copies, look-alikes, blurry shots and very large files.'],
  ['p5', ICON.places, '/places', 'Shows where you were', 'A map of your photos, with towns and trips. It works offline.'],
  ['p6', ICON.about, '/library', 'Answers questions', 'Open a photo and ask what it shows or what it says.'],
] as const

const MODELS = [
  ['Finding faces', 'SCRFD', 'InsightFace, non-commercial research use'],
  ['Recognising faces', 'AdaFace and LVFace', 'AdaFace follows its training data; LVFace is MIT'],
  ['Smart search', 'SigLIP 2', 'Apache 2.0'],
  ['Text in photos', 'PP-OCR', 'Apache 2.0'],
  ['Questions about a photo', 'Qwen3.5', 'Apache 2.0'],
]

export function AboutView() {
  const { status, people } = useApp()
  return (
    <div className="about">
      <header className="cover p4">
        <div>
          <h1>VisageFolio</h1>
          <p>Teach it a face. It finds that person across your photos and videos and files them in one folder, all on your own computer.</p>
          {!!status?.photos && <dl className="told">
            <div><dt>In your library</dt><dd>{n(status.photos)}</dd></div>
            <div><dt>Faces found</dt><dd>{n(status.faces)}</dd></div>
            <div><dt>People you named</dt><dd>{n(people.length)}</dd></div>
          </dl>}
          {status && <p>Version {status.version}</p>}
        </div>
        <Mascot />
      </header>
      <section>
        <h2>What it does</h2>
        <ul className="can">{CAN.map(([hue, d, to, title, text]) => (
          <li key={title}><a href={`#${to}`}><Tile hue={hue} d={d} /><strong>{title}</strong><span>{text}</span></a></li>))}</ul>
      </section>
      <section className="slab maker">
        <div><p>Designed and developed by</p><h2>Koustav Kumar Mondal</h2>
          <a className="link" href="mailto:contact@koustavmondal.com">contact@koustavmondal.com</a></div>
        <div className="actions">
          <a className="button primary" href="mailto:contact@koustavmondal.com?subject=VisageFolio">Send an email</a>
          <a className="button" href="https://koustavmondal.com" target="_blank" rel="noreferrer">Visit website</a></div>
      </section>
      <section>
        <h2>Your privacy</h2>
        <p>VisageFolio answers only on this computer and never uploads a photo. It goes online only to download what a feature needs, once, when you turn it on.
          Everything it learns stays in its data folder, which you can open from <a href="#/settings">Settings</a>.</p>
      </section>
      <section>
        <h2>AI models inside</h2>
        <table><thead><tr><th scope="col">Used for</th><th scope="col">Model</th><th scope="col">Licence</th></tr></thead>
          <tbody>{MODELS.map(([use, name, terms]) => <tr key={use}><td>{use}</td><td><b>{name}</b></td><td>{terms}</td></tr>)}</tbody></table>
        <p className="quiet">These models belong to their authors. The face models are for non-commercial use, so check their terms before using VisageFolio in a business.
          Town names come from <b>GeoNames</b> (CC BY 4.0). The map outline comes from <b>Natural Earth</b> (public domain).</p>
      </section>
    </div>
  )
}
