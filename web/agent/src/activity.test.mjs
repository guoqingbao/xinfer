import test from 'node:test'
import assert from 'node:assert/strict'
import { histogram, parseEvent } from './activity.mjs'

test('API header timing and error status use the server log format', () => {
  assert.deepEqual(
    parseEvent({ kind: 'error', message: 'GET /v1/models · 404 Not Found · headers 0 ms' }),
    { method: 'GET', path: '/v1/models', status: '404 Not Found', headers: '0' },
  )
  const session = 'a'.repeat(32)
  assert.deepEqual(parseEvent({ kind: 'tool', message: session + ' · run · 114 ms' }), {
    session,
    name: 'run',
    duration: '114',
  })
  assert.deepEqual(parseEvent({ kind: 'system', message: 'Unstructured activity' }), {})
})
test('inference handles missing rates and cached tokens', () => {
  const details = parseEvent({
    kind: 'inference',
    message:
      'Sequence 0 · Model · 100 input · 80 cached · 1 output · first token 10 ms (2000.0 tok/s) · decode 0 ms (— tok/s)',
  })
  assert.deepEqual(details, {
    sequence: '0',
    model: 'Model',
    input: '100',
    cached: '80',
    output: '1',
    first: '10',
    prefill: '2000.0',
    decode: '0',
    rate: '—',
  })
})
test('volume includes the latest event and counts coincident events', () => {
  const rows = [
    { ts: 1600, kind: 'api' },
    { ts: 1000, kind: 'api' },
    { ts: 1600, kind: 'error' },
  ]
  const { bins, max } = histogram(rows)
  assert.equal(bins[0].total, 1)
  assert.deepEqual(bins.at(-1).kinds, { api: 1, error: 1 })
  assert.equal(max, 2)
  assert.equal(histogram([rows[0], rows[2]]).max, 2)
})
