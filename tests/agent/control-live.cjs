// Destructive by design. Use a separate, disposable local Agent, never the normal test URL.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { setTimeout: sleep } = require('node:timers/promises')

const url = new URL(process.env.XINFER_DISPOSABLE_AGENT_URL)
assert.equal(url.hostname, '127.0.0.1')
assert.equal(url.protocol, 'http:')
assert(url.hash.startsWith('#token=') && url.port)
const headers = { Authorization: 'Bearer ' + url.hash.slice(7), 'Content-Type': 'application/json' }

async function api(path, body) {
  const r = await fetch(new URL('/api/' + path, url), {
    headers,
    method: body ? 'POST' : 'GET',
    body: JSON.stringify(body),
    redirect: 'error',
    signal: AbortSignal.timeout(5000),
  })
  assert.equal(r.status, 200, path)
  return r.json()
}

async function waitFor(check) {
  for (let i = 0; i < 200; i++) {
    if (await check()) return
    await sleep(50)
  }
  assert.fail('Timed out waiting for ' + check)
}

;(async () => {
  const initial = await api('state')
  assert(initial.managed && !Object.keys(initial.jobs).length)
  assert.equal((await api('stats?range=day')).live.active.length, 0)
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
  try {
    const page = await browser.newPage({ locale: 'en-US', viewport: { width: 1280, height: 900 } })
    const errors = []
    page.on('pageerror', (e) => errors.push(e.message))
    await page.goto(url.href)
    await page.getByText('Settings', { exact: true }).first().click()
    const panel = page.locator('.modelServer')
    const status = panel.getByRole('status')
    const dialog = page.locator('dialog')
    for (const action of ['Restart', 'Stop']) {
      await panel.getByRole('button', { name: action, exact: true }).click()
      await dialog.getByText(/interrupts active inference/).waitFor()
      const session = await api('sessions', {
        mode: 'read', executor: 'local', cwd: initial.root, thinking: false,
        system: 'Answer in English without tools.',
      })
      const path = 'sessions/' + session.id
      await api(path + '/run', {
        prompt: 'Here is some context. '.repeat(950) + 'Count from one to five hundred in words.',
      })
      await waitFor(async () => (await api('stats?range=day')).live.active.length === 1)
      const { live_context, events } = await api(path)
      assert(live_context.usage.prompt_tokens > 4000)
      assert(!events.some((e) => e.kind === 'context'))
      if (action === 'Stop') {
        await api(path + '/stop', {})
        await waitFor(async () => !(await api(path)).status)
        assert.equal((await api(path)).live_context, null)
      }
      // Catch the window where the job has gone away but a GPU forward is still running.
      assert.equal((await api('stats?range=day')).live.active.length, 1, 'Increase prefill chunk size')
      const started = Date.now()
      const response = page.waitForResponse((r) => new URL(r.url()).pathname === '/api/server')
      await dialog.getByRole('button', { name: action + ' server' }).click()
      assert.deepEqual(await (await response).json(), { accepted: true })
      await status.waitFor()
      await waitFor(async () => {
        try {
          await api('state')
          return false
        } catch (e) {
          if (e.cause?.code === 'ECONNREFUSED') return true
          if (['ECONNRESET', 'UND_ERR_SOCKET'].includes(e.cause?.code)) return false
          throw e
        }
      })
      const elapsed = Date.now() - started
      assert(elapsed < 3000, 'Agent listener waited for GPU cleanup')
      if (action === 'Restart') {
        await status.waitFor({ state: 'hidden', timeout: 180000 })
        const next = await api('state')
        assert.notEqual(next.instance, initial.instance)
        assert.equal(next.model, initial.model)
        const saved = await api(path)
        assert.equal(saved.status, null)
        assert.equal(saved.live_context, null)
        assert.deepEqual(saved.events.map((e) => e.kind), ['user', 'stopped'])
      }
      console.log(action, 'during prefill OK, listener closed in', elapsed, 'ms')
    }
    assert.deepEqual(errors, [])
  } finally {
    await browser.close()
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
