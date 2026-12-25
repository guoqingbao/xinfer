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
  cwd: '/workspace/test-service',
  mode: 'smart',
  executor: 'local',
  updated: Date.now() - 3600 * 1000 * (i + 1),
}))
let deletes = [],
  shouldFail = false
let state = {
  model: 'Qwen4-35B-A3B-FP8',
  jobs: { session3: 'working' },
  limit: 32768,
  root: '/workspace',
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
    await p.locator('.session').first().click()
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
