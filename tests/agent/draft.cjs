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
  source: 'huggingface',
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
    const gib = 2 ** 30
    const offload = {
      backend: 'disk',
      devices: [2],
      available: 12 * gib,
      bank_bytes: 6 * gib,
      choices: [
        { value: 2048, gpu_bytes: 7 * gib },
        { value: 4096, gpu_bytes: 9 * gib },
      ],
    }
    const large = {
      ...model,
      current: false,
      id: 'large',
      name: 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S',
      path: '/cache/hub/models--ISTA-DASLab--Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/snapshots/910b6e20c9764098ef08b708df2e2be98a3c8394/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf',
      format: 'GGUF · IQ2_S',
      gpu_bytes: 11 * gib,
      drafts: [],
      required: null,
      offload,
    }
    library.models.push(large)
    for (const disk of [true, false]) {
      library.metal = disk
      if (!disk) {
        large.name = 'MoE'
        offload.backend = 'cpu'
        offload.host_available = 32 * gib
        offload.choices[0].value = 8
        offload.choices[1].value = 16
      }
      await button('Rescan models').click()
      await p.getByText('Fits with offload', { exact: true }).waitFor()
      await button('Ready to switch').click()
      await button(disk ? 'Disk offload' : 'CPU offload').click()
      const slider = p.getByRole('slider', { name: 'Weights on GPU' })
      assert.equal(await slider.inputValue(), '1')
      await slider.press('Home')
      assert.match(await slider.getAttribute('aria-valuetext'), /64%/)
      await button('Use recommended').click()
      assert.equal(await slider.inputValue(), '1')
      await slider.press('ArrowLeft')
      if (!disk) assert.match(await p.locator('.weightSplit dl').innerText(), /26.0 GiB/)
      for (const width of [390, 1440]) {
        await p.setViewportSize({ width, height: width === 390 ? 760 : 920 })
        assert(await p.locator('dialog').evaluate((e) => e.scrollWidth <= e.clientWidth))
        if (process.env.SCREENSHOTS)
          await p.screenshot({
            path: process.env.SCREENSHOTS + '/' + offload.backend + width + '.png',
          })
      }
      await p.locator('dialog .primary').click()
      await p.locator('.modelServer [role=status]').waitFor()
      assert.deepEqual(changes.splice(0), [
        {
          action: 'switch',
          model: large.id,
          offload: disk ? 2048 : 8,
          devices: [2],
          confirmed: true,
          instance: state.instance,
        },
      ])
      await p.reload()
      await settings()
    }
    large.devices = [2]
    large.required = 1
    offload.cpu_dense = true
    await button('Rescan models').click()
    const entry = p.locator('.modelEntry').filter({ hasText: 'MoE' })
    await entry.getByText('Fits on 1 GPU').waitFor()
    await entry.locator('summary').click()
    await button('CPU offload').click()
    assert.match(await p.locator('.weightSplit dl').innerText(), /30.0 GiB/)
    await p.getByRole('slider', { name: 'Weights on GPU' }).press('Home')
    assert.match(await p.locator('.weightSplit dl').innerText(), /28.0 GiB/)
    await button('Cancel').click()
    large.devices = []
    large.required = null
    delete offload.cpu_dense
    Object.assign(offload, { host_short: true, host_available: gib, choices: [], devices: [] })
    await button('Rescan models').click()
    await p.getByText(/CPU offload needs/).waitFor()
    assert.equal(await button('CPU offload').count(), 0)
    library.models.pop()
    delete library.active_draft
    await p.evaluate(() => localStorage.setItem('language', 'zh'))
    await p.reload()
    await p.getByText('设置', { exact: true }).first().click()
    await button('重启并启用 DFlash2').click()
    await p.locator('dialog').getByText(draft.path, { exact: true }).waitFor()
    await button('取消').click()
    await button('切换并启用 DFlash2').waitFor()
    assert.deepEqual(errors, [])
    console.log('Draft discovery, model switching, CPU and disk offload controls OK')
  } finally {
    await b.close()
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
