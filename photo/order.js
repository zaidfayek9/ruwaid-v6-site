// Stitch order for the live reveal: layer by layer, face groups last, and
// inside each pass walk to the nearest next stitch so the needle travels
// sensibly. Shared by the engine worker and the main-thread fallback.
export function order(r) {
  const nn = (list) => {
    if (list.length < 3) return list;
    const C = 24, gw = Math.ceil(r.Wc / C) + 1, gh = Math.ceil(r.H / C) + 1;
    const cells = Array.from({ length: gw * gh }, () => []);
    list.forEach((st, i) => {
      const p = st.pts;
      for (const e of [0, 1]) {
        const q = e ? p[p.length - 1] : p[0];
        cells[Math.max(0, Math.min(gh - 1, (q[1] / C) | 0)) * gw + Math.max(0, Math.min(gw - 1, (q[0] / C) | 0))].push(i * 2 + e);
      }
    });
    const used = new Uint8Array(list.length), out = [];
    let cur = list[0].pts[list[0].pts.length - 1];
    used[0] = 1; out.push(list[0]);
    for (let k = 1; k < list.length; k++) {
      const cx = Math.max(0, Math.min(gw - 1, (cur[0] / C) | 0)), cy = Math.max(0, Math.min(gh - 1, (cur[1] / C) | 0));
      let best = -1, bd = 1e18, found = -1;
      for (let rad = 0; rad < Math.max(gw, gh); rad++) {
        if (found >= 0 && rad > found + 1) break;
        for (let y = cy - rad; y <= cy + rad; y++) {
          if (y < 0 || y >= gh) continue;
          for (let x = cx - rad; x <= cx + rad; x++) {
            if (x < 0 || x >= gw) continue;
            if (Math.max(Math.abs(x - cx), Math.abs(y - cy)) !== rad) continue;
            const cl = cells[y * gw + x];
            for (let m = cl.length - 1; m >= 0; m--) {
              const code = cl[m], i = code >> 1;
              if (used[i]) { cl[m] = cl[cl.length - 1]; cl.pop(); continue; }
              const p = list[i].pts, q = (code & 1) ? p[p.length - 1] : p[0];
              const d = (q[0] - cur[0]) ** 2 + (q[1] - cur[1]) ** 2;
              if (d < bd) { bd = d; best = code; if (found < 0) found = rad; }
            }
          }
        }
      }
      if (best < 0) break;
      const i = best >> 1;
      used[i] = 1;
      const st = list[i];
      if (best & 1) { const rv = { ...st, pts: st.pts.slice().reverse() }; out.push(rv); cur = rv.pts[rv.pts.length - 1]; }
      else { out.push(st); cur = st.pts[st.pts.length - 1]; }
    }
    return out;
  };
  const groups = [];
  for (const q of r.stitches) { const v = q.faceGroup ?? -1; if (v >= 0 && groups.indexOf(v) < 0) groups.push(v); }
  const seq = [];
  for (const Ly of [1, 2, 3]) for (const grp of [-1, ...groups]) {
    const part = r.stitches.filter((st) => st.layer === Ly && (st.faceGroup ?? -1) === grp);
    for (const st of nn(part)) seq.push(st);
  }
  return seq;
}
