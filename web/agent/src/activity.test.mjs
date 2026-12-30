import test from 'node:test'
import assert from 'node:assert/strict'
import { histogram, parseEvent, cacheRate } from './activity.mjs'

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

test('Engram activity counts GPU and CPU hits once and retains small misses', () => {
  const ngram = {seq:0, prefill:true, hits:80, gpu_hits:10, misses:10, evictions:1, used:10, capacity:32, wait_ms:385}
  assert.deepEqual(parseEvent({kind:'ngram',message: JSON.stringify(ngram)}),{ngram})
  assert.equal(cacheRate(ngram),'90.0%')
  assert.equal(cacheRate({...ngram, hits:100000, misses:1}),'>99.9%')
  assert.deepEqual(parseEvent({kind:'ngram', message:'unstructured'}),{})
  assert.deepEqual(parseEvent({kind:'ngram', message:'{}'}),{})
})
