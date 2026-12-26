// Keep the original log message available even if the server adds a new format.
export function parseEvent({ kind, message }) {
  const api = message.match(/^([A-Z]+) (.+) · (\d{3}[^·]*) · headers (\d+) ms$/)
  if (api) {
    const [, method, path, status, headers] = api
    return { method, path, status, headers }
  }
  const inference = message.match(
    /^Sequence (\d+) · (.+) · (\d+) input · (\d+) cached · (\d+) output · first token (\d+) ms \(([\d.]+|—) tok\/s\) · decode (\d+) ms \(([\d.]+|—) tok\/s\)$/,
  )
  if (kind === 'inference' && inference) {
    const [, sequence, model, input, cached, output, first, prefill, decode, rate] = inference
    return { sequence, model, input, cached, output, first, prefill, decode, rate }
  }
  const action = message.match(/^([0-9a-f]{32}) · ([^·]+?)(?: · (\d+) ms)?$/)
  if (action) {
    const [, session, name, duration] = action
    return { session, name, duration }
  }
  return {}
}

export function histogram(rows, count = 60) {
  const start = Math.min(...rows.map((r) => r.ts))
  const end = Math.max(...rows.map((r) => r.ts))
  const bins = Array.from({ length: count }, () => ({ total: 0, kinds: {} }))
  const width = (end - start + 1) / count
  for (const { ts, kind } of rows) {
    const bin = bins[Math.floor((ts - start) / width)]
    bin.total++
    bin.kinds[kind] = (bin.kinds[kind] || 0) + 1
  }
  return { start, end, width, bins, max: Math.max(...bins.map((b) => b.total)) }
}
