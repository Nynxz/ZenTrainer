// ComfyUI 0.50 serves every route a second time under /api and deprecates the unprefixed ones
// (they will be removed). Older ComfyUI has only the unprefixed paths: detect once at start-up.

let prefixed = false

/** Probe the server once: does it serve the /api-prefixed routes (ComfyUI 0.50+)? Call before any
 *  other URL helper; the API base is frozen for the life of the page. */
export async function detectApiPrefix(): Promise<void> {
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(), 4000)
  try {
    const res = await fetch('/api/system_stats', { cache: 'no-store', signal: ctl.signal })
    prefixed = res.ok && (res.headers.get('content-type') ?? '').includes('json')
  } catch {
    prefixed = false
  } finally {
    clearTimeout(timer)
  }
}

/** A ZenTrainer engine route (the engine registers /zentrainer/api/...; 0.50+ mirrors it under /api). */
export function apiUrl(path: string): string {
  return (prefixed ? '/api' : '') + '/zentrainer/api' + path
}

/** One of ComfyUI's own routes (/settings, /object_info, /upload/...), as this server expects it. */
export function comfyApi(path: string): string {
  return (prefixed ? '/api' : '') + path
}
