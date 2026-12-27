import test from 'node:test'
import assert from 'node:assert/strict'
import { addPromptUsage, fileRevisions, latestTodos, timeline, todoItems } from './timeline.mjs'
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

test('session hit rate uses token totals across turns, compaction and cold prompts', () => {
  const history = { input: 1000, cached: 900 }
  const page = [
    { kind: 'context', data: { usage: { prompt_tokens: 500, prompt_tokens_details: { cached_tokens: 300 } } } },
    { kind: 'compaction', data: { before: 500, after: 50 } },
  ]
  const atCompaction = addPromptUsage(history, page)
  assert.deepEqual(atCompaction, { input: 1500, cached: 1200 })
  const live = [
    { kind: 'context', data: { usage: { prompt_tokens: 100, completion_tokens: 40 } } },
    { kind: 'user', data: { content: 'Continue' } },
    { kind: 'context', data: { usage: null } },
  ]
  const totals = addPromptUsage(atCompaction, live)
  assert.deepEqual(totals, { input: 1600, cached: 1200 })
  assert.equal(totals.cached / totals.input, 0.75)
  assert.deepEqual(addPromptUsage(null, []), { input: 0, cached: 0 })
})

test('show every saved file revision alongside its tool, including legacy direct writes', () => {
  const revisions = [
    { path: 'new', kind: 'added', diff: '--- /dev/null\n+++ new\n' },
    { path: 'old', kind: 'deleted', diff: '--- old\n+++ /dev/null\n' },
    { path: 'empty', kind: 'added', diff: '' },
  ]
  const [group] = timeline([
    { kind: 'call', data: { id: 'a' } },
    { kind: 'tool', data: { id: 'a', revisions } },
    { kind: 'call', data: { id: 'b' } },
    { kind: 'tool', data: { id: 'b', path: 'edit', diff: '--- before\n+++ after\n' } },
    { kind: 'call', data: { id: 'pending' } },
  ])
  const all = group.items.flatMap((item) => fileRevisions(item.result))
  assert.deepEqual(all.slice(0, 3), revisions)
  assert.equal(all[3].kind, 'modified')
  assert.equal(all.length, 4)
  for (const { path, kind, diff } of revisions.slice(0, 2)) {
    assert.deepEqual(fileRevisions({ path, diff, revisions: [] }), [{ path, kind, diff }])
  }
  assert.deepEqual(fileRevisions({ output: 'unchanged', diff: '' }), [])
})

test('live task list follows successful results across polls and preserves past updates', () => {
  const first = [{ content: 'Inspect', status: 'in_progress', priority: 'high' }]
  const second = [
    { content: 'Inspect', status: 'completed' },
    { content: 'Port', status: 'in_progress' },
    { content: 'Build', status: 'pending' },
    { content: 'Optional', status: 'cancelled' },
  ]
  const call = (id, todos) => ({ kind: 'call', data: { id, call: { name: 'todowrite', args: { todos } } } })
  const result = (id, todos) => ({ kind: 'tool', data: { id, name: 'todowrite', output: JSON.stringify(todos) } })
  const events = [call('a', first), result('a', first), { kind: 'compaction' }, call('b', second)]
  assert.deepEqual(latestTodos(events), first)
  events.push(result('b', second), { kind: 'assistant', data: { content: 'Working' } })
  assert.deepEqual(latestTodos(events), second)
  assert.deepEqual(latestTodos(events.slice(4)), second)
  assert.deepEqual(timeline([{ kind: 'tool', data: { name: 'todowrite', output: '[]' } }]), [])
  assert.deepEqual(todoItems(timeline(events)[0].items[0].result), first)
  events.push(result('c', []))
  assert.deepEqual(latestTodos(events), [])
})

test('failed, skipped or malformed updates never replace the last confirmed task list', () => {
  const plan = [{ content: 'Build', status: 'pending' }]
  const tool = (fields) => ({ kind: 'tool', data: { name: 'todowrite', ...fields } })
  const events = [
    tool({ output: JSON.stringify(plan) }),
    tool({ output: '[]', error: true }),
    tool({ output: '[]', skipped: true }),
    tool({ output: '[]', name: 'run' }),
    tool({ output: 'invalid' }),
    tool({ output: '[null]' }),
    tool({ output: '[{"status":"unknown","content":"invalid"}]' }),
  ]
  assert.deepEqual(latestTodos(events), plan)
  assert.deepEqual(latestTodos([...events, { kind: 'user' }]), [])
})
