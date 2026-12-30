// Each successful todowrite result replaces the full plan. A proposal can
// be rejected, skipped, or still waiting for its result in the next poll.
export function todoItems(result) {
  if (result?.name !== 'todowrite' || result.error || result.skipped) return null
  try {
    const items = JSON.parse(result.output)
    if (
      !Array.isArray(items) ||
      !items.every(
        (item) =>
          typeof item?.content === 'string' &&
          ['pending', 'in_progress', 'completed', 'cancelled'].includes(item.status),
      )
    )
      return null
    return items
  } catch {
    return null
  }
}

export function latestTodos(events) {
  for (let i = events.length - 1; i >= 0; i--) {
    const { kind, data } = events[i]
    if (kind === 'user') break
    if (kind !== 'tool') continue
    const todos = todoItems(data)
    if (todos) return todos
  }
  return []
}

// Shell calls can touch several paths. Direct file tools and older sessions
// carry a single unified diff, with /dev/null marking a missing side.
export function fileRevisions(result) {
  if (result?.revisions?.length) return result.name
    ? result.revisions.map(r => ({ ...r, observed: true }))
    : result.revisions
  if (!result?.diff) return []
  const { path, diff } = result
  let kind
  if (path) {
    if (/^(--- \/dev\/null$|new file mode )/m.test(diff)) kind = 'added'
    else if (/^(\+\+\+ \/dev\/null$|deleted file mode )/m.test(diff)) kind = 'deleted'
    else kind = 'modified'
  }
  return [{ path, diff, kind }]
}

// Tool deltas, usage events and approval decisions can arrive in different
// polls. Only visible messages and terminal events end a group.
export function timeline(events, older = false) {
  const rows = []
  let group,
    pending,
    activity = older ? null : []
  for (const event of events) {
    const { kind, id, data } = event
    if (kind === 'call') {
      if (!group) {
        group = { kind: 'tools', id, items: [] }
        rows.push(group)
      }
      pending = { id, d: data }
      group.items.push(pending)
    } else if (kind === 'decision' && pending) {
      pending.decision = data.allow
      pending.scope = data.scope
    } else if (kind === 'tool') {
      if (pending && pending.d.id === data.id) {
        pending.result = data
        pending = undefined
      }
      activity?.push(data)
    } else if (kind === 'assistant' && data.content?.trim()) {
      rows.push({ ...event, activity: data.phase === 'commentary' || data.tool_calls?.length ? null : activity?.slice() })
      group = pending = undefined
    } else if (['user', 'stopped', 'error', 'git', 'compaction'].includes(kind)) {
      if (kind === 'user') activity = []
      rows.push(event)
      group = pending = undefined
    }
  }
  return rows
}

// Count input tokens once per completed agent request. Compaction changes
// the context window, but doesn't discard previously processed prompts.
export function addPromptUsage(previous, events) {
  let input = previous?.input ?? 0
  let cached = previous?.cached ?? 0
  for (const { kind, data } of events) {
    if (kind !== 'context' || !data.usage?.prompt_tokens) continue
    input += data.usage.prompt_tokens
    cached += data.usage.prompt_tokens_details?.cached_tokens ?? 0
  }
  return { input, cached }
}
