import test from 'node:test'
import assert from 'node:assert/strict'
import { timeline } from './timeline.mjs'
test('group related calls before each plain message and preserve approvals', () => {
  const events = []
  const add = (kind, data = {}) => events.push({ kind, data, id: events.length + 1 })
  add('user', { content: 'inspect' })
  add('assistant', { content: 'Looking', tool_calls: [{}] })
  add('call', { id: 'first' })
  add('decision', { allow: true })
  add('context')
  add('context')
  add('tool', { id: 'first', output: 'one' })
  add('assistant', { content: '  ', tool_calls: [{}] })
  add('call', { id: 'second' })
  const partial = timeline(events)
  assert.deepEqual(
    partial.map((r) => r.kind),
    ['user', 'assistant', 'tools'],
  )
  assert.equal(partial.at(-1).items.length, 2)
  assert.equal(partial.at(-1).items[0].decision, true)
  assert.equal(partial.at(-1).items[0].result.output, 'one')
  assert.equal(partial.at(-1).items[1].result, undefined)
  add('tool', { id: 'second', output: 'two' })
  add('assistant', { content: 'Next step', tool_calls: [{}] })
  add('call', { id: 'first' })
  add('tool', { id: 'first', output: 'three' })
  add('assistant', { content: 'Done' })
  const rows = timeline(events)
  assert.deepEqual(
    rows.map((r) => r.kind),
    ['user', 'assistant', 'tools', 'assistant', 'tools', 'assistant'],
  )
  assert.equal(rows.at(-1).activity.length, 3)
  assert.equal(rows[4].items[0].result.output, 'three')
  assert.equal(rows[2].items[0].result.output, 'one')
})
test('historical rows remain separate across stops, errors, git and steering', () => {
  for (const kind of ['stopped', 'error', 'user', 'git']) {
    const rows = timeline(['call', kind, 'call'].map((kind, id) => ({ kind, id, data: { id } })))
    assert.deepEqual(
      rows.map((r) => r.kind),
      ['tools', kind, 'tools'],
    )
  }
})

test('hide partial tool totals until the start of the turn is available', () => {
  const page = [
    { kind: 'call', id: 3, data: { id: 'second' } },
    { kind: 'tool', id: 4, data: { id: 'second' } },
    { kind: 'assistant', id: 5, data: { content: 'Finished' } },
  ]
  assert.equal(timeline(page, true).at(-1).activity, undefined)
  assert.equal(
    timeline(
      [{ kind: 'user', id: 1, data: {} }, { kind: 'tool', id: 2, data: { id: 'first' } }, ...page],
      true,
    ).at(-1).activity.length,
    2,
  )
})
