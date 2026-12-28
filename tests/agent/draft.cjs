// Run against the embedded Agent UI bundle without starting an inference server.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')

const draft = {
  id: 'draft-id',
  name: 'Qwen4-35B-A3B-DFlash2',
  path: '/cache/companion',
  bytes: 790326352,
  proposals: 7,
  devices: [2],
}
const model = {
  id: 'active',
  name: 'Qwen4-35B-A3B-FP8',
  current: true,
  devices: [],
  drafts: [draft],
  path: '/cache/target',
  supported: true,
  format: 'FP8',
  gpu_bytes: 32 * 2 ** 30,
  required: 1,
}
const library = {
  gpus: [{ id: 2, total: 80 * 2 ** 30, free: 12 * 2 ** 30, reclaim: 50 * 2 ** 30 }],
  hub: '/cache/hub',
  folders: [],
  single_node: true,
  models: [
    model,
    {
      ...model,
      current: false,
      id: 'other',
      name: 'Qwen3.5-35B-A3B',
      devices: [2],
      path: '/cache/other',
      drafts: [{ ...draft, name: 'Qwen3.5-DFlash2', id: 'another' }],
    },
  ],
}
const state = {
  instance: 'test-server',
  managed: true,
  model: model.name,
  jobs: {},
  sessions: [],
  root: '/workspace',
  workspaces: ['/workspace'],
  presets: {},
  executors: [],
  limit: 32768,
}
;(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
  try {
    const p = await b.newPage({ locale: 'en-US', viewport: { width: 1440, height: 920 } })
    p.setDefaultTimeout(5000)
    const changes = [],
      errors = []
    p.on('pageerror', (e) => errors.push(e.message))
    await p.route('**/*', async (r) => {
      const req = r.request(),
        url = new URL(req.url()).pathname
      if (['/', '/app.css', '/app.js'].includes(url))
        return r.fulfill({ path: 'web/agent/' + (url === '/' ? 'index.html' : 'dist' + url) })
      if (url === '/api/state') return r.fulfill({ json: state })
      if (url === '/api/models') return r.fulfill({ json: library })
      if (url === '/api/server') changes.push(req.postDataJSON())
      return r.fulfill({ json: {} })
    })
    const settings = async () => {
      await p.goto('http://localhost:19567/#token=fixture')
      await p.getByText('Settings', { exact: true }).first().click()
      await p.locator('.modelEntry').first().waitFor()
    }
    const button = (name) => p.getByRole('button', { name, exact: true })
    const confirm = async (target, companion) => {
      await p.locator('dialog .primary').click()
      await p.locator('.modelServer [role=status]').waitFor()
      assert.deepEqual(changes.splice(0), [
        {
          action: 'switch',
          model: target,
          ...(companion ? { draft: companion } : {}),
          devices: [2],
          instance: state.instance,
          confirmed: true,
        },
      ])
      await p.reload()
      await settings()
    }
    await settings()
    await p.locator('.modelServer').getByText(draft.name).waitFor()
    // FP8 weights alone must not make the cache switch appear.
    const cache = p.getByRole('switch', { name: 'Quantized KV cache' })
    assert.equal(await cache.count(), 0)
    for (const enabled of [false, true]) {
      state.fp8 = {
        enabled,
        ranks: [
          { sm: 80, backend: 'Native', software: true },
          { sm: 90, backend: 'Native', software: false },
        ],
      }
      await p.reload()
      await settings()
      assert.equal(await cache.getAttribute('aria-checked'), String(enabled))
      const description = await p.locator('.cacheOption small').innerText()
      assert.match(description, /SM80 · Native, SM90 · Native/)
      assert.match(description, /Software FP8/)
      await cache.click()
      await p.locator('dialog').getByText(enabled ? 'FP8 → Auto' : 'Auto → FP8').waitFor()
      await button('Cancel').click()
      assert.deepEqual(changes, [])
    }
    delete state.fp8
    await p.reload()
    await settings()
    assert.equal(await cache.count(), 0)
    for (const width of [390, 1440]) {
      await p.setViewportSize({ width, height: 920 })
      const cards = p.locator('.draftOptions')
      assert.equal(await cards.count(), 2)
      assert(await cards.evaluateAll((nodes) => nodes.every((e) => e.scrollWidth <= e.clientWidth)))
      if (process.env.SCREENSHOTS)
        await p.screenshot({
          path: process.env.SCREENSHOTS + '/draft-hint-' + width + '.png',
          animations: 'disabled',
        })
    }
    await button('Restart with DFlash2').click()
    await p.locator('dialog').getByText(draft.path, { exact: true }).waitFor()
    await button('Cancel').click()
    assert.deepEqual(changes, [])
    await button('Restart with DFlash2').click()
    await confirm('active', 'draft-id')
    await p.locator('.modelSearch input').fill('Qwen3.5-DFlash2')
    assert.equal(await p.locator('.modelEntry').count(), 1)
    await button('Switch with DFlash2').click()
    await p.locator('dialog').getByText('GPU 2', { exact: false }).waitFor()
    await confirm('other', 'another')
    draft.devices = []
    await button('Rescan models').click()
    await p
      .locator('.modelServer')
      .getByText(/Unavailable with current memory/)
      .waitFor()
    assert.equal(await button('Restart with DFlash2').count(), 0)
    draft.devices = [2]
    library.active_draft = draft.path
    await button('Rescan models').click()
    await p.getByText('DFlash2 active').waitFor()
    assert.equal(await button('Restart with DFlash2').count(), 0)
    await button('Switch').click()
    await confirm('other')
    delete library.active_draft
    await p.evaluate(() => localStorage.setItem('language', 'zh'))
    await p.reload()
    await p.getByText('设置', { exact: true }).first().click()
    await button('重启并启用 DFlash2').click()
    await p.locator('dialog').getByText(draft.path, { exact: true }).waitFor()
    await button('取消').click()
    await button('切换并启用 DFlash2').waitFor()
    assert.deepEqual(errors, [])
    console.log('Draft discovery, search, restart, switch and active status OK')
  } finally {
    await b.close()
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
