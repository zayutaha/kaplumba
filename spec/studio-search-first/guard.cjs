module.exports = async function postTool(p, approved, signal) {
  if (p.name !== "read_page" || !busy || approved) return postOriginal(p, approved, signal);
  let a;
  try { a = JSON.parse(p.args); } catch { return postOriginal(p, approved, signal); }
  const urls = Array.isArray(a?.urls) ? a.urls : [a?.url];
  if (!urls.length || urls.length > 4 || urls.some(u => typeof u !== "string") ||
      (urls.length > 1 && a.mode === "full")) return postOriginal(p, approved, signal);
  const reads = busy.pageReads ??= new Set();
  const keys = [], fresh = [];
  for (const u of urls) {
    let id;
    try { const url = new URL(u); url.hash = ""; id = url.href; } catch { id = u; }
    const key = JSON.stringify([id, a.mode || "part", urls.length > 1 ? 0 : Number(a.start || 0),
      urls.length > 1 || a.mode === "full" ? null : a.end ?? null]);
    if (!reads.has(key)) { reads.add(key); keys.push(key); fresh.push(u); }
  }
  if (!fresh.length) return {ok:true,output:"Already requested this section. Use the earlier result, read a new range or choose another source."};
  let result;
  try {
    const request = fresh.length === urls.length ? p : {...p,args:JSON.stringify({urls:fresh})};
    result = await postOriginal(request, approved, signal);
    return result;
  } finally {
    if (!result?.ok || result.denied || result.needs_approval || !result.output)
      for (const key of keys) reads.delete(key);
  }
}
