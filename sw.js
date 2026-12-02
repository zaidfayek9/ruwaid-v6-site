// Ruwaid photo-tools cache: the 22MB of models and wasm are cached on first
// use and served from the cache afterwards, so repeat visits do not re-download
// (browser HTTP cache alone is evicted aggressively on phones).
const C = 'ruwaid-photo-v2';
self.addEventListener('install', (e) => { self.skipWaiting(); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== C).map((k) => caches.delete(k)))).then(() => clients.claim())); });
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || !u.pathname.includes('/photo/')) return;
  e.respondWith(
    caches.match(e.request).then((hit) => hit || fetch(e.request).then((res) => {
      if (res && res.ok) { const cp = res.clone(); caches.open(C).then((c) => c.put(e.request, cp)); }
      return res;
    }))
  );
});
