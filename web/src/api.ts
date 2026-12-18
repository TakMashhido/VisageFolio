export interface Job {
  id: number; kind: string; key: string; title: string
  state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  message: string; progress: number; result: any; error: string | null
  queued_at: number; started_at: number | null; finished_at: number | null; left: number | null; steps: Step[]
}
export interface Step { name: string; done: number | null; total: number | null; seconds: number; current: boolean }
export interface Ended {
  id: number; kind: string; key: string; title: string; state: 'done' | 'failed' | 'cancelled'
  result: any; error: string | null; steps: Step[]; started_at: number; finished_at: number
}
export interface Settings {
  scan_on_start: boolean; videos: boolean; auto_text: boolean; ask_minutes: number
  mode: 'move' | 'copy'; layout: Layout; sort_videos: boolean; dest: string
}
export interface Storage { home: string; database: number; previews: number; models: { faces: number; search: number; text: number; ask: number } }
export interface Status {
  version: string; ready: boolean; on_gpu: boolean | null
  gpu: { name: string; used: number; total: number } | null
  photos: number; faces: number; unreadable: number; people: number; people_dir: string; dest: string
  layout: Layout; search: SearchState; videos: number; tiny: number; trash: number; hidden: number; text: SearchState & { auto: boolean }; ask: boolean
}
export type Layout = 'person' | 'year' | 'month'
export interface SearchState { ready: boolean; done: number; total: number }
export interface Folder { id: number; path: string; photos: number; online: boolean }
export interface Metrics {
  version: number; at: number; kind: 'starter' | 'trained' | 'baseline'; validated: boolean; photos: number
  recall?: number; recall_tough?: number | null; found_or_asked?: number; false_accept?: number
  strangers?: number; known_negatives?: number; seconds?: number; device?: string; note?: string; set_aside?: number
}
export interface Person {
  id: number; name: string; strictness: number; cover: number | null; matched: number; unsure: number
  references: number; waiting: number; folder: string; model: Metrics | null; new_answers: number; pinned: boolean
}
export interface PersonDetail extends Person {
  coverage: { photos: number; facing: number; left: number; right: number; dim: number; small: number; tips: string[] }
  history: Metrics[]
  training: { face_id: number; photo_id: number; value: number; source: string; kind: string }[]
}
export interface PhotoItem { id: number; name: string; w: number | null; h: number | null; t: number | null; error: string | null; fav: boolean; d: number | null; s: number }
export interface FaceBox {
  id: number; x1: number; y1: number; x2: number; y2: number; quality: number; at: number | null
  person_id: number | null; name: string | null; state: 'match' | 'unsure' | null; conf: number | null; confirmed: number
}
export interface PhotoDetail { id: number; path: string; name: string; w: number; h: number; t: number | null; how: string | null; saved: number; size: number; faces: FaceBox[]; fav: boolean; tag: string | null; albums: { id: number; name: string }[]
  duration: number | null; text: string | null; trash: boolean; hidden: boolean
  place: { id: number | null; name: string | null; region: string | null; country: string | null; how: string; lat: number; lon: number } | null }
export interface Bin { total: number; bytes: number; folder: string }
export interface Card { face_id: number; photo_id: number; conf: number | null; why: 'doubt' | 'new-look' | 'check' | 'reference' | 'again' }
export interface Group { id: number; photos: number; faces: number[] }
export interface Preview {
  dest: string; mode: string; total: number; moves: number; copies: number; already: number; missing: number
  videos: number; copy_bytes: number; per_person: { id: number; name: string; folder: string; count: number }[]
}
export interface Batch {
  id: number; created_at: number; mode: string; dest: string; people: string[]; undone_at: number | null
  done: number; failed: number; undone: number
}
export interface Town { id: number; name: string; region: string; country: string }
export interface Place { key: string; name: string; region: string; region_key: string; country: string; country_key: string; lat: number; lon: number; count: number; covers: number[] }
export interface Trip { name: string; start: number; end: number; count: number; covers: number[] }
export interface Understood { people: { id: number; name: string }[]; when: string | null; place: { key: string; name: string } | null; fav: boolean; text: string }
export interface Found { total: number; items: PhotoItem[]; understood: Understood | null; close?: boolean; inside?: number }
/** What an album was made for. */
export type AlbumKind = 'all' | 'photo' | 'video'
export interface Album { id: number; name: string; kind: AlbumKind; count: number; videos: number; covers: number[] }
/** Every photo that fits a query, without the photos themselves. */
export interface Lot { ids: number[]; videos: number; bytes: number }
export interface Facets {
  years: { year: number; count: number }[]; tags: { name: string; count: number; covers: number[] }[]; favourites: number; albums: Album[]
  videos: { count: number; bytes: number; covers: number[] }; places: Place[]
}
export interface Memory { year: number; ago: number; exact: boolean; items: PhotoItem[] }
export interface HomeData { memories: Memory[]; recent: PhotoItem[]; search: SearchState }
export interface StoryData {
  months: { month: string; count: number }[]; first: PhotoItem[]; latest: PhotoItem[]; best: PhotoItem[]
  together: { id: number; name: string; count: number }[]; places: { name: string; count: number }[]; alone: number; total: number
}
export interface Twins {
  at: number | null; folder: string
  copy: { groups: number; extra: number; bytes: number }; low: { groups: number; extra: number; bytes: number }; alike: { groups: number; extra: number; bytes: number }
}
export interface TwinPhoto { id: number; path: string; name: string; folder: string; w: number; h: number; size: number; t: number; keep: number }
export interface TwinGroups { total: number; groups: { id: number; photos: TwinPhoto[] }[] }
/** A card in the vault: an album, or a person who is hidden from People. `card` is null for an album that goes when it is empty. */
export interface VaultCard { name: string; count: number; videos: number; covers: string[]; card: string | null; person: boolean }
export interface VaultState { exists: boolean; open: boolean; albums?: VaultCard[]; total?: number; bytes?: number }
export interface VaultItem { id: string; name: string; album: string; t: number | null; w: number; h: number; d: number | null; size: number; path: string; more: number }
export interface Browse {
  path: string; parent: string | null; dirs: string[]; images: number; places: { name: string; path: string }[]
}

async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const form = body instanceof FormData
  let res: Response
  try {
    res = await fetch('/api' + url, {
      method,
      headers: { 'X-VisageFolio': '1', ...(body && !form ? { 'Content-Type': 'application/json' } : {}) },
      body: form ? body : body ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new Error('VisageFolio is not running. Start it again with “uv run visagefolio”.')
  }
  const data = await res.json().catch(() => null)
  if (!res.ok) {
    const d = data?.detail
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d[0]?.msg : `Request failed (${res.status}).`)
  }
  return data as T
}

export const get = <T,>(url: string) => call<T>('GET', url)
export const post = <T,>(url: string, body?: unknown) => call<T>('POST', url, body)
export const patch = <T,>(url: string, body: unknown) => call<T>('PATCH', url, body)
export const del = <T,>(url: string) => call<T>('DELETE', url)

export const thumb = (id: number) => `/api/photos/${id}/thumb`
export const full = (id: number, face?: number) => `/api/photos/${id}/full${face ? `?face=${face}` : ''}`
export const clip = (id: number, convert?: boolean) => `/api/photos/${id}/video${convert ? '?convert=true' : ''}`
export const face = (id: number) => `/api/faces/${id}/thumb`

/** Hand a file to the browser's own downloads. */
export const save = (url: string) => {
  const a = Object.assign(document.createElement('a'), { href: url, download: '' })
  document.body.append(a)
  a.click()
  a.remove()
}
/** Download one photo as it is, or several as a ZIP. Returns how many files were no longer there. */
export async function download(ids: number[]) {
  const r = await post<{ ticket: string; missing: number }>('/photos/download', { ids })
  save(ids.length === 1 ? `/api/photos/${ids[0]}/download` : `/api/download/${r.ticket}`)
  return r.missing
}

/** Ask about a photo. `onText` gets the answer so far, again and again as it grows. */
export async function askPhoto(id: number, question: string, signal: AbortSignal, onText: (t: string) => void) {
  const res = await fetch(`/api/photos/${id}/ask`, {
    method: 'POST', signal, headers: { 'X-VisageFolio': '1', 'Content-Type': 'application/json' }, body: JSON.stringify({ question }) })
  if (!res.ok || !res.body) throw new Error((await res.json().catch(() => null))?.detail ?? 'The question could not be answered.')
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let text = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) return text
    onText(text += value)
  }
}

const IMAGE = /\.(jpe?g|png|webp|hei[cf]|avif|bmp|tiff?)$/i
export const isPhoto = (f: File) => IMAGE.test(f.name)

/** Upload in small groups so hundreds of photos never sit in memory. `onSent` gets each group once it is safely stored. */
export async function uploadReferences(person: number, files: File[], onSent: (stored: File[], done: number) => void) {
  const images = files.filter(isPhoto)
  let saved = 0
  for (let i = 0; i < images.length; i += 12) {
    const form = new FormData()
    images.slice(i, i + 12).forEach(f => form.append('files', f, f.name))
    const r = await post<{ saved: number }>(`/people/${person}/photos`, form)
    saved += r.saved
    onSent(images.slice(i, i + 12), Math.min(i + 12, images.length) / images.length)
  }
  return saved
}

/** Files from a drop, walking into any dropped folders. */
export async function droppedFiles(dt: DataTransfer): Promise<File[]> {
  const roots = [...dt.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean) as FileSystemEntry[]
  if (!roots.length) return [...dt.files]
  const out: File[] = []
  const walk = async (e: FileSystemEntry): Promise<void> => {
    if (e.isFile) {
      out.push(await new Promise<File>((ok, no) => (e as FileSystemFileEntry).file(ok, no)))
    } else {
      const reader = (e as FileSystemDirectoryEntry).createReader()
      for (;;) {
        const part = await new Promise<FileSystemEntry[]>((ok, no) => reader.readEntries(ok, no))
        if (!part.length) break
        for (const x of part) await walk(x)
      }
    }
  }
  for (const r of roots) await walk(r)
  return out
}

export const n = (x: number) => x.toLocaleString()
export const plural = (x: number, one: string, many = one + 's') => `${n(x)} ${x === 1 ? one : many}`
/** Photos and videos, counted apart. */
export const things = (total: number, videos = 0) =>
  [(total > videos || !total) && plural(total - videos, 'photo'), videos > 0 && plural(videos, 'video')].filter(Boolean).join(' and ')
export const bytes = (b: number) => (b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(b < 1e7 ? 1 : 0) + ' MB' : Math.ceil(b / 1e3) + ' KB')
export const length = (s: number) => {
  const t = Math.round(s), h = Math.floor(t / 3600), m = Math.floor(t / 60) % 60, x = String(t % 60).padStart(2, '0')
  return h ? `${h}:${String(m).padStart(2, '0')}:${x}` : `${m}:${x}`
}
/** How long something takes, in words. */
export const lasting = (s: number) => {
  if (s < 60) return `${Math.max(1, Math.round(s))} s`
  const m = Math.round(s / 60)
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h${m % 60 ? ` ${m % 60} min` : ''}`
}
export const day = (t: number) =>
  new Date(t * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'long', year: 'numeric' })
export const when = (t: number) =>
  new Date(t * 1000).toLocaleString(undefined, { day: 'numeric', month: 'short', year: 'numeric', hour: 'numeric', minute: '2-digit' })
