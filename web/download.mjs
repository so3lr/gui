// Downloads for the page and its workers: gzip decoded on the way in, and the model weights kept
// in the browser's cache.

// Some static hosts deliver .gz as a file; others set Content-Encoding and Fetch has already
// decompressed the response: the first two bytes tell.
export async function decodedBytes(response) {
  const reader = response.body.getReader();
  let head = new Uint8Array(0);
  while (head.length < 2) {
    const { value, done } = await reader.read();
    if (done) break;
    const joined = new Uint8Array(head.length + value.length);
    joined.set(head);
    joined.set(value, head.length);
    head = joined;
  }
  const stream = new ReadableStream({
    start(controller) { if (head.length) controller.enqueue(head); },
    async pull(controller) {
      const { value, done } = await reader.read();
      if (done) controller.close();
      else controller.enqueue(value);
    },
    cancel: (reason) => reader.cancel(reason),
  });
  const gzip = head[0] === 0x1f && head[1] === 0x8b;
  return new Response(gzip ? stream.pipeThrough(new DecompressionStream('gzip')) : stream).arrayBuffer();
}

const WEIGHTS_CACHE = 'so3lr-weights-v1', REVALIDATE_MS = 3600_000;
const cacheable = () =>
  typeof caches !== 'undefined' &&
  location.protocol === 'https:' &&
  !['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
// response headers that change with the file, and the names the cached copy keeps them under
const TAGS = { ETag: 'X-SO3LR-ETag', 'Last-Modified': 'X-SO3LR-Last-Modified' };
const inFlightWeights = new Map();
const evictGen = new Map();
const weightUrl = (key) => new URL('./browser-engine/so3lr-tauri-' + key + '.bin.gz', import.meta.url);

export function evictWeights(key) {
  evictGen.set(key, (evictGen.get(key) ?? 0) + 1);
  if (!cacheable()) return Promise.resolve();
  return caches.open(WEIGHTS_CACHE).then((cache) => cache.delete(weightUrl(key))).catch(() => {});
}

// The weights of Tauri S, M or L (key s, m or l), decoded: from the cache, which a copy older than an
// hour leaves (for the next load) if the file on the server has changed.
export function fetchWeights(key) {
  if (inFlightWeights.has(key)) return inFlightWeights.get(key);
  const gen = evictGen.get(key) ?? 0;
  const loading = (async () => {
    const url = weightUrl(key);
    const cache = cacheable() ? await caches.open(WEIGHTS_CACHE).catch(() => null) : null;
    const cached = await cache?.match(url).catch(() => null);
    if (cached) {
      const bytes = await cached.arrayBuffer();
      const at = Number(cached.headers.get('X-SO3LR-Cached-At'));
      if (at && Date.now() - at > REVALIDATE_MS && navigator.onLine !== false)
        fetch(url, { method: 'HEAD' }).then((now) => {
          if (!now.ok || (evictGen.get(key) ?? 0) !== gen) return;
          const changed = ([header, kept]) => {
            const [a, b] = [now.headers.get(header), cached.headers.get(kept)];
            return a && b && a !== b;
          };
          if (Object.entries(TAGS).some(changed)) return cache.delete(url);
          const headers = { 'Content-Type': 'application/octet-stream', 'X-SO3LR-Cached-At': String(Date.now()) };
          for (const [header, kept] of Object.entries(TAGS)) {
            const val = now.headers.get(header) || cached.headers.get(kept);
            if (val) headers[kept] = val;
          }
          return cache.put(url, new Response(bytes, { headers }));
        }).catch(() => {});
      return bytes;
    }
    const response = await fetch(url);
    if (!response.ok) throw Error('Could not load the browser model (' + response.status + ').');
    const bytes = await decodedBytes(response);
    if (cache && bytes.byteLength && (evictGen.get(key) ?? 0) === gen) {
      const headers = { 'Content-Type': 'application/octet-stream', 'X-SO3LR-Cached-At': String(Date.now()) };
      for (const [header, kept] of Object.entries(TAGS))
        if (response.headers.get(header)) headers[kept] = response.headers.get(header);
      cache.put(url, new Response(bytes, { headers })).catch(() => {});
    }
    return bytes;
  })();
  inFlightWeights.set(key, loading);
  const clear = () => inFlightWeights.delete(key);
  loading.then(clear, clear);
  return loading;
}
