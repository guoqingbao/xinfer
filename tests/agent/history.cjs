// Exercise the built bundle with isolated browser fixtures. No inference server required.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const logs = Array.from({ length: 310 }, (_, i) => ({
  id: 310 - i,
  ts: Date.now() - i * 1200,
  ...(i % 2
    ? { kind: 'tool', message: 'a'.repeat(32) + ' · run · 114 ms' }
    : {
        kind: 'inference',
        message:
          'Sequence ' +
          i +
          ' · Model · 732 input · 0 cached · 48 output · first token 235 ms (3114.9 tok/s) · decode 388 ms (121.1 tok/s)',
      }),
}))
const mock = [
  'Test Qwen4 on GPU 0',
  'Review the cache implementation',
  'Inspect benchmark results',
  'Analyze server logs',
]
let sessions = mock.map((title, i) => ({
  id: 'session' + i,
  title,
  workspace: i === 3 ? '/other' : '/workspace',
  cwd: i === 3 ? '/other' : '/workspace/test-service',
  mode: 'smart',
  executor: 'local',
  updated: Date.now() - 3600 * 1000 * (i + 1),
}))
let streaming = { status: 'thinking', decode_tps: 87.25 }
let deletes = [],
  shouldFail = false
const changes = []
const library = {
  gpus: [{ id: 0, total: 80 * 2 ** 30, free: 12 * 2 ** 30, reclaim: 50 * 2 ** 30 }],
  hub: '/cache/hub',
  folders: [],
  single_node: true,
  models: [
    { id: 'a', name: 'Available', supported: true, required: 1, devices: [0] },
    { id: 'b', name: 'Draft', supported: false, reason: 'Unsupported architecture', devices: [] },
    { id: 'c', name: 'Busy', supported: true, required: 1, devices: [] },
  ].map((m) => ({ ...m, format: 'FP8', path: '/cache/' + m.id, gpu_bytes: 32 * 2 ** 30 })),
}
let state = {
  instance: 'test-server',
  managed: true,
  model: 'Qwen4-35B-A3B-FP8',
  jobs: { session3: 'working' },
  limit: 32768,
  root: '/workspace',
  workspaces: ['/workspace', '/other'],
  chat_port: 8201,
  presets: { Engineer: 'Test' },
  executors: [],
}
const serve = async (r) => {
  const req = r.request(),
    u = new URL(req.url()),
    url = u.pathname,
    q = u.searchParams
  if (['/', '/app.css', '/app.js'].includes(url))
    return r.fulfill({ path: 'web/agent/' + (url === '/' ? 'index.html' : 'dist' + url) })
  const done = (json) => r.fulfill({ json })
  if (url === '/api/state') return done({ ...state, sessions })
  if (url === '/api/workspaces') {
    const { path } = req.postDataJSON()
    if (!path.startsWith('/'))
      return r.fulfill({ status: 400, json: { error: 'Enter an absolute path' } })
    state.workspaces.push(path)
    return done({ root: path })
  }
  if (url === '/api/models') {
    if (req.method() === 'POST') {
      const { path, remove } = req.postDataJSON()
      library.folders = remove ? [] : [path]
      return done({ ok: true })
    }
    return done(library)
  }
  if (url === '/api/server') {
    changes.push(req.postDataJSON())
    return done({ accepted: true })
  }
  if (url === '/api/logs')
    return done(
      logs
        .filter(
          (e) =>
            (!+q.get('before') || e.id < +q.get('before')) &&
            (!q.get('kind') || q.get('kind') === e.kind) &&
            e.message.toLowerCase().includes(q.get('search').toLowerCase()),
        )
        .slice(0, 150),
    )
  if (url === '/api/stats') return done({ live: {}, series: [], hardware: {} })
  if (url.endsWith('/git')) return done({ repo: { files: [], branch: 'main', branches: [] } })
  if (url.startsWith('/api/sessions/')) {
    const id = url.split('/').pop()
    if (req.method() === 'DELETE') {
      if (shouldFail) return r.fulfill({ status: 400, json: { error: 'Stop the session first' } })
      assert(sessions.some((e) => e.id === id))
      deletes.push(id)
      sessions = sessions.filter((e) => e.id !== id)
      return done({})
    }
    if (id === 'session3') {
      const events = streaming.events?.filter((e) => e.id > +q.get('after')) || []
      return done({ ...streaming, events })
    }
    if (id === 'session0' && q.get('after') === '0')
      return done({
        events: [{ id: 1, kind: 'context', data: { usage: { total_tokens: 4096 }, decode_tps: 61.75 } }],
      })
    return done({ events: [] })
  }
  return done({})
}
;(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 920 } })
    const errors = []
    p.on('pageerror', (e) => {
      errors.push(e.message)
      console.error(e.message)
    })
    p.setDefaultTimeout(5200)
    await p.route('**/*', serve)
    await p.goto('http://localhost:19567/#token=sample')
    const wait = (ms) => p.waitForTimeout(ms)
    const snap = async (name) => {
      if (process.env.SCREENSHOTS) {
        await wait(550)
        await p.screenshot({ path: process.env.SCREENSHOTS + '/' + name + '.png' })
      }
    }
    const click = async (s) => p.locator(s).first().click()
    const logsOpen = () => p.getByText('Logs', { exact: true }).first().click()
    const group = (root) => p.locator('.workspaceGroup[aria-label="' + root + '"]')
    await group('/other').waitFor()
    for (const [width, height] of [
      [1440, 920],
      [1280, 720],
      [1024, 768],
      [390, 844],
      [320, 568],
      [740, 360],
    ]) {
      await p.setViewportSize({ width, height })
      if (width <= 800 && !(await p.locator('.rail').isVisible()))
        await p.getByRole('button', { name: 'Navigation' }).click()
      const layout = await p.locator('.rail').evaluate((rail) => ({
        height: rail.querySelector('.sessions').clientHeight,
        overflow: rail.scrollWidth > rail.clientWidth || rail.scrollHeight > rail.clientHeight,
      }))
      assert(!layout.overflow, 'Sidebar overflow at ' + width)
      assert(
        layout.height >= height * (height < 480 ? 0.35 : 0.5),
        'Workspace list too short at ' + width,
      )
    }
    await click('.brand .icon')
    await p.setViewportSize({ width: 1440, height: 920 })
    assert.equal(await group('/workspace').locator('.session').count(), 3)
    assert.equal(await group('/other').locator('.session').count(), 1)
    await group('/workspace').locator('.workspaceToggle').click()
    assert.equal(await p.locator('.session').count(), 1)
    await p.locator('.workspaceSearch input').fill('Qwen4')
    assert.equal(await p.locator('.workspaceGroup').count(), 1)
    assert.equal(await group('/workspace').locator('.session').count(), 1)
    await p.locator('.workspaceSearch input').fill('')
    await group('/workspace').locator('.workspaceToggle').click()
    await p.getByTitle('New session in /other').click()
    await p.locator('.workspaceCrumb[title="/other"]').waitFor()
    await p.getByTitle('Add workspace', { exact: true }).click()
    await p.locator('dialog input').fill('relative')
    await click('dialog .primary')
    await p.locator('dialog [role=alert]').waitFor()
    await p.locator('dialog input').fill('/projects/other')
    await click('dialog .primary')
    await p.locator('.workspaceCrumb[title="/projects/other"]').waitFor()
    await snap('workspaces')
    await p.reload()
    await group('/projects/other').locator('.emptyWorkspace').waitFor()
    await group('/other').locator('.session').click()
    await p.locator('.workspaceCrumb[title="/other"]').waitFor()
    console.log('Workspace grouping, search, add, validation and reopen OK')
    await p.getByText('Settings', { exact: true }).first().click()
    await p.locator('.modelEntry').first().waitFor()
    assert.equal(await p.locator('.modelEntry button').count(), 1)
    await p.getByText('62.0 GiB available after unload').waitFor()
    await p.getByText('Add model cache folder', { exact: true }).click()
    await p.locator('.library form input').fill('/models')
    await click('.library form button')
    await p.getByText('/models', { exact: true }).waitFor()
    await p.getByRole('button', { name: 'Remove from discovery' }).click()
    await p.getByText('/models', { exact: true }).waitFor({ state: 'detached' })
    for (const name of ['Restart', 'Stop', 'Switch']) {
      await p.getByRole('button', { name, exact: true }).click()
      await p.locator('dialog').waitFor()
      await p.getByRole('button', { name: 'Cancel' }).click()
    }
    assert.deepEqual(changes, [])
    await p.getByRole('button', { name: 'Ready to switch' }).click()
    assert.equal(await p.locator('.modelEntry').count(), 1)
    await click('.modelEntry button')
    await click('dialog .primary')
    await p.locator('.modelServer [role=status]').waitFor()
    assert.deepEqual(changes, [
      { action: 'switch', model: 'a', devices: [0], instance: 'test-server', confirmed: true },
    ])
    console.log('Model library, eligibility and confirmation checks OK')
    await logsOpen()
    await p.locator('.logEntry').first().waitFor()
    await snap('activity')
    await click('.logEntry[data-kind=inference] summary')
    await p.locator('.logEntry[open] code').waitFor()
    await snap('activityopen')
    await p.locator('.logHeading button').click()
    await click('.logMore button')
    await p.locator('.logEntry').nth(299).waitFor({ state: 'attached' })
    assert.equal(await p.locator('.logEntry').count(), 300)
    await p.waitForTimeout(3300)
    assert.equal(await p.locator('.logEntry').count(), 300)
    console.log('Paging and freeze OK')
    await p.locator('.kindPicker select').selectOption('tool')
    await p.waitForFunction(() => document.querySelector('.logEntry')?.dataset.kind === 'tool')
    assert.equal(await p.locator('.logEntry:not([data-kind=tool])').count(), 0)
    await p.locator('.logSearch input').fill('nothing to find here')
    await p.getByText('No matching activity', { exact: true }).waitFor()
    await click('.logEmpty button')
    await p.locator('.logEntry').first().waitFor()
    await click('.logHeading button')
    await p.evaluate(() => localStorage.setItem('theme', 'dark'))
    await p.reload()
    await logsOpen()
    await snap('activitydark')
    await p.setViewportSize({ width: 390, height: 844 })
    await snap('activitymobile')
    assert.equal(await p.locator('.activityPage').evaluate((e) => e.scrollWidth <= e.clientWidth), true)
    await p.getByRole('button', { name: 'Navigation' }).click()
    await p.locator('.session').nth(3).click()
    const speed = p.locator('.decodeSpeed')
    await p.getByText('87.3 tok/s', { exact: true }).waitFor()
    streaming = { status: 'working', decode_tps: null }
    await p.getByTitle('Most recent decoding speed').waitFor()
    assert.equal(await speed.textContent(), '87.3 tok/s')
    streaming = { status: 'thinking', decode_tps: 0 }
    await wait(800)
    assert.equal(await speed.textContent(), '87.3 tok/s')
    streaming = {
      status: 'working',
      events: [{ id: 2, ts: Date.now(), kind: 'context', data: { decode_tps: 94.5, usage: {} } }],
    }
    await p.getByText('94.5 tok/s', { exact: true }).waitFor()
    await wait(4000)
    assert.equal(await speed.textContent(), '94.5 tok/s')
    await p.getByText('— tok/s', { exact: true }).waitFor({ timeout: 2000 })
    streaming = { status: 'thinking', decode_tps: 88.5 }
    await p.getByText('88.5 tok/s', { exact: true }).waitFor()
    console.log('Decode speed hold, timeout and resume OK')
    await p.getByRole('button', { name: 'Navigation' }).click()
    await group('/other').locator('.chosen').waitFor()
    assert(
      await group('/other')
        .locator('.chosen')
        .evaluate((row) => {
          const area = row.closest('.sessions').getBoundingClientRect()
          const bounds = row.getBoundingClientRect()
          return bounds.top >= area.top && bounds.bottom <= area.bottom + 1
        }),
    )
    await p.locator('.session').first().click()
    await p.getByText('Last 61.8 tok/s', { exact: true }).waitFor()
    assert.equal(await p.locator('.decodeSpeed.decoding').count(), 0)
    assert(await p.locator('.beneath').evaluate((el) => el.scrollWidth <= el.clientWidth))
    await p.locator('.composer textarea').fill('Unsaved draft')
    await p.getByRole('button', { name: 'Navigation' }).click()
    const btn = (i) => p.locator('.sessionRow .icon').nth(i)
    assert(await btn(3).isDisabled())
    await btn(1).click()
    await snap('history-mobile')
    await p.getByRole('button', { name: 'Cancel' }).click()
    assert.equal(deletes.length, 0)
    await btn(1).click()
    shouldFail = true
    await click('dialog .danger')
    await p.locator('[role=alert]').waitFor()
    assert.equal(deletes.length, 0)
    shouldFail = false
    await click('dialog .danger')
    await p.locator('dialog').waitFor({ state: 'detached' })
    assert.deepEqual(deletes, ['session1'])
    assert.equal(await p.locator('.composer textarea').inputValue(), 'Unsaved draft')
    await p.setViewportSize({ width: 1440, height: 920 })
    await p.evaluate(() => localStorage.setItem('theme', 'light'))
    await p.reload()
    await btn(0).click()
    await snap('history')
    await click('dialog .danger')
    await p.locator('dialog').waitFor({ state: 'detached' })
    assert.deepEqual(deletes, ['session1', 'session0'])
    assert.equal(await p.evaluate(() => sessionStorage.getItem('session')), null)
    await p.locator('.session').first().click()
    await p.getByRole('button', { name: 'Session settings' }).first().click()
    await click('dialog .danger')
    await p
      .getByRole('dialog', { name: 'Delete session' })
      .getByRole('button', { name: 'Delete session' })
      .click()
    await p.locator('dialog').first().waitFor({ state: 'detached' })
    assert.deepEqual(deletes, ['session1', 'session0', 'session2'])
    await p.evaluate(() => {
      localStorage.setItem('language', 'zh')
      localStorage.setItem('theme', 'dark')
    })
    await p.reload()
    await p.locator('.navitem').nth(2).click()
    await p.getByText('活动日志', { exact: true }).waitFor()
    await snap('activityzh')
    assert.deepEqual(errors, [])
    console.log('Activity filters and all deletion UI checks OK')
  } finally {
    await b.close()
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
