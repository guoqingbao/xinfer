// Exercise the built bundle with isolated browser fixtures. No inference server required.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const capture = 'The following batches for capture: [1, 2, 3, 4, 5, 6, 7, 8]'
const timestamp = '2026-12-26T01:31:19.580144Z'
const reserve =
  'Workspace memory reserve: 0.25 GB (flashinfer 0 MB, cutlass 0 MB, moe_pool 0 MB, flash_splitk 81 MB, transient 64 MB)'
const output =
  capture +
  '\n\x1b[2m' +
  timestamp +
  '\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mcandle_vllm\x1b[0m\x1b[2m:\x1b[0m ' +
  reserve
// The same instant is midnight on January 1 in the viewer's time zone.
const localMidnight = Date.parse('2023-12-31T16:00:00Z')
const logs = Array.from({ length: 310 }, (_, i) => ({
  id: 310 - i,
  ts: localMidnight - i * 1200,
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
const longSession = Array.from({ length: 140 }, (_, i) => [
  { kind: 'user', data: { content: 'Prompt ' + (i + 1) } },
  { kind: 'context', data: { usage: { total_tokens: (i + 1) * 100 }, decode_tps: i + 1 } },
  { kind: 'assistant', data: { content: 'Response ' + (i + 1) } },
])
  .flat()
  .map((e, i) => ({ ...e, id: i + 1, ts: Date.now() - 420000 + i * 1000 }))
const historyRequests = []
// Hold the first automatic backfill until the reader has scrolled up.
let releaseEarlier
const earlierReady = new Promise((resolve) => { releaseEarlier = resolve })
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
  ].map((m) => ({ ...m, source: 'huggingface', format: 'FP8', path: '/cache/' + m.id, gpu_bytes: 32 * 2 ** 30 })),
}
let state = {
  instance: 'test-server',
  managed: true,
  model: 'Qwen4-35B-A3B-FP8',
  jobs: { session3: 'working' },
  limit: 32768,
  root: '/workspace',
  home: '/home/alex/',
  workspaces: ['/workspace', '/other'],
  chat_port: 8201,
  presets: { Engineer: 'Test' },
  executors: [{ id: 'remote', name: 'Test remote', addr: 'localhost:9900', write: false }],
}
let loading
const serve = async (r) => {
  const req = r.request(),
    u = new URL(req.url()),
    url = u.pathname,
    q = u.searchParams
  if (['/', '/app.css', '/app.js'].includes(url))
    return r.fulfill({ path: 'web/agent/' + (url === '/' ? 'index.html' : 'dist' + url) })
  const done = (json) => r.fulfill({ json })
  if (loading && url === '/api/runtime') return r.fulfill({ status: 503, json: loading })
  if (loading && url === '/api/state') return r.fulfill({ status: 503, body: 'Loading' })
  if (url === '/api/state') return done({ ...state, sessions })
  if (url === '/api/workspaces/browse') {
    const { path } = req.postDataJSON()
    const tree = {
      '/home/alex/': ['Candle Tools', 'Downloads'],
      '/home/alex/Candle Tools/': ['src'],
      '/home/alex/Candle Tools/src/': [],
      '/projects/other': [],
    }
    const parent = path.replace(/[^/]+\/?$/, '')
    const dir = tree[path] ? path : parent
    if (!tree[dir]) return r.fulfill({ status: 400, json: { error: 'Cannot open folder' } })
    return done({
      parent,
      browse_only: path === state.home,
      partial: path !== dir,
      folders: tree[dir]
        .filter((name) => name.toLowerCase().startsWith(path.slice(dir.length).toLowerCase()))
        .map((name) => ({ name, path: dir + name + '/' })),
    })
  }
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
  if (url === '/api/stats') {
    assert.equal(q.get('tz'), 'Asia/Shanghai')
    const day = q.get('range') === 'day'
    const series = Array.from({ length: day ? 24 : 7 }, (_, i) => ({
      ts: localMidnight + (i - (day ? 9 : 6)) * (day ? 3600000 : 86400000),
      requests: 3,
      input: 800 + i * 10,
      cached: 500,
      output: 230,
      decoded: 227,
      decode: 3200,
      prefill: 500,
    }))
    return done({ live: {}, series, hardware: {} })
  }
  if (url.endsWith('/git')) return done({ repo: { files: [], branch: 'main', branches: [] } })
  if (url.startsWith('/api/sessions/')) {
    const id = url.split('/').pop()
    if (req.method() === 'PATCH') {
      const session = sessions.find((e) => e.id === id)
      Object.assign(session, req.postDataJSON())
      return done(session)
    }
    if (req.method() === 'DELETE') {
      if (shouldFail) return r.fulfill({ status: 400, json: { error: 'Stop the session first' } })
      assert(sessions.some((e) => e.id === id))
      deletes.push(id)
      sessions = sessions.filter((e) => e.id !== id)
      return done({})
    }
    if (id === 'session1' && q.get('before') === '0') {
      const events = ['run', 'start_process', 'process_status', 'read_file'].flatMap((name, i) => {
        const args =
          i === 3 ? { path: 'server.log' } : i === 2 ? { wait_seconds: 1 } : { command: 'candle-vllm' }
        const result = i === 0 ? '<em>literal text</em>' : output
        return [
          { id: 2 * i + 1, kind: 'call', data: { id: name, call: { name, args } } },
          { id: 2 * i + 2, kind: 'tool', data: { id: name, name, output: result, ms: 32 } },
        ]
      })
      events.push(
        { id: 9, kind: 'call', data: { id: 'web', call: { name: 'web_search', args: { query: 'Rust Option' } } } },
        { id: 10, kind: 'tool', data: { id: 'web', name: 'web_search', output: 'untrusted <img>', sources: [
          { url: 'https://doc.rust-lang.org/', title: 'Rust <em>docs</em>' },
          { url: 'javascript:alert(1)', title: 'unsafe' },
        ] } },
      )
      return done({ events })
    }
    if (id === 'session2') {
      historyRequests.push(q.toString())
      if (q.has('before')) {
        if (+q.get('before')) await earlierReady
        const end = (+q.get('before') || longSession.length + 1) - 1
        const start = Math.max(0, end - 126)
        return done({ events: longSession.slice(start, end), older: start > 0 })
      }
      const after = +q.get('after')
      return done({
        events: longSession.slice(after, after + 128),
        more: longSession.length > after + 128,
      })
    }
    if (id === 'session3') {
      const events = streaming.events?.filter((e) => e.id > +q.get('after')) || []
      return done({ ...streaming, events })
    }
    if (id === 'session0' && q.get('before') === '0')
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
    const p = await b.newPage({
      locale: 'en-US',
      timezoneId: 'Asia/Shanghai',
      viewport: { width: 1440, height: 920 },
    })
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
    const loraPicker = p.getByRole('combobox', { name: 'LoRA adapter' })
    assert.equal(await loraPicker.count(), 0)
    state.lora = ['terse', 'review']
    await loraPicker.waitFor()
    const openSession = async (i) => {
      await group('/workspace').locator('.session').nth(i).click()
      await p.locator('.loraPicker select:enabled').waitFor()
    }
    const chooseAdapter = async (value) => {
      await Promise.all([
        p.waitForResponse((r) => r.request().method() === 'PATCH'),
        loraPicker.selectOption(value),
      ])
      await p.locator('.loraPicker select:enabled').waitFor()
      assert.equal(await loraPicker.inputValue(), value)
    }
    await openSession(0)
    assert.deepEqual(await loraPicker.locator('option').allTextContents(), ['Base model', 'terse', 'review'])
    await chooseAdapter('terse')
    await openSession(1)
    assert.equal(await loraPicker.inputValue(), '')
    await chooseAdapter('review')
    await openSession(0)
    assert.equal(await loraPicker.inputValue(), 'terse')
    state.lora = ['review']
    await loraPicker.locator('option:disabled').waitFor({ state: 'attached' })
    await chooseAdapter('')
    assert.deepEqual(await loraPicker.locator('option').allTextContents(), ['Base model', 'review'])
    await openSession(1)
    assert.equal(await loraPicker.inputValue(), 'review')
    await chooseAdapter('')
    state.lora = []
    await loraPicker.waitFor({ state: 'detached' })
    console.log('LoRA selection, session isolation and unload OK')
    await p.getByTitle('New session in /other').click()
    await p.locator('.workspaceCrumb[title="/other"]').waitFor()
    await click('.beneath .cwd')
    const directoryHelp = p.locator('dialog #cwd-help')
    assert.equal(await p.locator('dialog input[name=cwd]').inputValue(), '.')
    assert.equal(await directoryHelp.locator('code').textContent(), '/other')
    assert.match(await directoryHelp.textContent(), /“\.”.*subfolder.*Add workspace/)
    await p.locator('dialog select[name=executor]').selectOption('remote')
    assert.match(await directoryHelp.textContent(), /remote executor/)
    assert.doesNotMatch(await directoryHelp.textContent(), /\/other|Add workspace/)
    await p.keyboard.press('Escape')
    await click('.beneath .cwd')
    assert.equal(await directoryHelp.locator('code').textContent(), '/other')
    await click('dialog .primary')
    await p.getByTitle('Add workspace', { exact: true }).click()
    const picker = p.getByRole('dialog', { name: 'Add workspace' })
    const folderPath = picker.getByRole('combobox')
    const folder = (name) => picker.getByRole('option', { name, exact: true })
    await folder('Downloads').waitFor()
    assert.equal(await folderPath.inputValue(), state.home)
    assert(await p.locator('dialog .primary').isDisabled())
    await p.keyboard.type('can')
    await folder('Candle Tools').waitFor()
    assert.equal(await folderPath.inputValue(), state.home + 'can')
    assert.equal(await picker.getByRole('option').count(), 1)
    await folderPath.press('ArrowDown')
    await folderPath.press('Enter')
    await folder('src').click()
    await p.getByText('No subfolders.', { exact: true }).waitFor()
    assert.equal(await folderPath.inputValue(), state.home + 'Candle Tools/src/')
    await p.getByTitle('Parent folder').click()
    await folder('src').waitFor()
    await p.getByTitle('Home folder').click()
    await folder('Downloads').waitFor()
    assert.equal(state.workspaces.length, 2, 'Browsing must not add a workspace')
    await folderPath.fill(state.home + 'missing')
    await p.getByText('No matching folders.', { exact: true }).waitFor()
    await p.locator('dialog input').fill('relative')
    await click('dialog .primary')
    await p.locator('dialog [role=alert]').waitFor()
    await p.locator('dialog input').fill('/projects/other')
    await click('dialog .primary')
    await p.locator('.workspaceCrumb[title="/projects/other"]').waitFor()
    await snap('workspaces')
    await p.reload()
    await group('/projects/other').locator('.emptyWorkspace').waitFor()
    const long = group('/workspace').locator('.session').nth(2)
    const timeline = p.locator('.timeline')
    const readContext = () => p.locator('.inspector .value').textContent()
    const atBottom = () =>
      timeline.evaluate((el) => el.scrollHeight - el.scrollTop - el.clientHeight < 2)
    await long.click()
    await p.getByText('Response 140', { exact: true }).waitFor()
    assert.equal(historyRequests[0], 'before=0')
    assert.equal(await readContext(), '42.7%')
    assert(await atBottom())
    assert.equal(await timeline.locator('.answer').count(), 42)
    await click('.sessionhead button')
    assert.match(await directoryHelp.textContent(), /directory is fixed/)
    assert.equal(await p.locator('dialog input[name=cwd]').isEditable(), false)
    await p.keyboard.press('Escape')
    assert.equal(
      await timeline
        .locator('.answer')
        .last()
        .evaluate((el) => getComputedStyle(el).animationName),
      'none',
    )
    const web = p.getByRole('button', { name: 'Web search', exact: true })
    assert.equal(await web.getAttribute('aria-pressed'), 'false')
    const webDialogs = []
    const recordDialog = async (dialog) => {
      webDialogs.push(dialog.message())
      await dialog.dismiss()
    }
    p.on('dialog', recordDialog)
    await web.click()
    assert.deepEqual(webDialogs, [])
    await p.locator('.webToggle[aria-pressed=true]').waitFor()
    assert.equal(sessions[2].web, true)
    await snap('history-latest')
    await p.getByRole('button', { name: 'Session settings' }).first().click()
    const threshold = p.getByRole('slider')
    assert.equal(await threshold.inputValue(), '80')
    await threshold.press('End')
    assert.equal(await threshold.inputValue(), '95')
    await threshold.press('Home')
    assert.equal(await threshold.inputValue(), '50')
    await snap('compact-settings')
    await p.getByRole('button', { name: 'Save settings' }).click()
    await p.locator('.inspector .compactHint').getByText('50%').waitFor()
    assert.equal(sessions[2].compact_percent, 50)
    // Let the scroll handler update the anchor before the older page arrives.
    await timeline.evaluate((el) => new Promise((resolve) => {
      el.addEventListener('scroll', () => resolve(), { once: true })
      el.scrollTop = 0
    }))
    const firstPrompt = p.getByText('Prompt 99', { exact: true })
    const topBefore = (await firstPrompt.boundingBox()).y
    releaseEarlier()
    await p.getByText('Prompt 1', { exact: true }).waitFor()
    assert(Math.abs((await firstPrompt.boundingBox()).y - topBefore) < 2)
    assert.equal(await timeline.locator('.answer').count(), 140)
    assert.equal(await p.locator('.loadHistory').count(), 0)
    assert.equal(await readContext(), '42.7%')
    await p.waitForFunction(
      () => document.querySelector('.timeline')?.getAttribute('aria-busy') === 'false',
    )
    await wait(1400)
    assert(historyRequests.includes('after=420'))
    assert.equal(await timeline.locator('.answer').count(), 140)
    await group('/workspace').locator('.session').first().click()
    await p.getByText('Last 61.8 tok/s', { exact: true }).waitFor()
    await long.click()
    await p.getByText('Response 140', { exact: true }).waitFor()
    assert(await atBottom())
    assert.equal(await readContext(), '42.7%')
    assert.equal(await web.getAttribute('aria-pressed'), 'true')
    await web.click()
    p.off('dialog', recordDialog)
    assert.deepEqual(webDialogs, [])
    await p.locator('.webToggle[aria-pressed=false]').waitFor()
    assert.equal(sessions[2].web, false)
    console.log('Open at latest reply, stable context, anchored older pages and forward polling OK')
    await group('/workspace').locator('.session').nth(1).click()
    assert.equal(await web.getAttribute('aria-pressed'), 'false')
    await click('.grouphead')
    const tools = p.locator('.toolgroup .tool')
    await tools.nth(4).locator('summary').click()
    const source = p.locator('.webSources a')
    await source.waitFor()
    assert.equal(await source.count(), 1)
    assert.equal(await source.textContent(), 'doc.rust-lang.org · Rust <em>docs</em>')
    assert.equal(await source.getAttribute('rel'), 'noopener noreferrer')
    await tools.nth(4).locator('summary').click()
    await tools.nth(0).locator('summary').click()
    assert.equal(await tools.nth(0).locator('pre.terminal').textContent(), '<em>literal text</em>')
    assert.equal(await tools.nth(0).locator('pre.terminal em').count(), 0)
    await tools.nth(0).locator('summary').click()
    const clean = capture + '\n' + timestamp + '  INFO candle_vllm: ' + reserve
    await p.evaluate(() =>
      Object.defineProperty(navigator, 'clipboard', {
        value: {
          writeText: async (text) => {
            window.copied = text
          },
        },
      }),
    )
    for (const i of [1, 2, 3]) {
      const tool = tools.nth(i)
      await tool.locator('summary').click()
      const result = tool.locator('pre.terminal')
      assert.equal(await result.textContent(), clean)
      assert(
        await result.evaluate((el, stamp) => {
          const time = [...el.children].find((e) => e.textContent === stamp)
          const info = [...el.children].find((e) => e.textContent === ' INFO')
          return (
            getComputedStyle(time).opacity < 1 &&
            getComputedStyle(info).color !== getComputedStyle(el).color &&
            getComputedStyle(el.lastElementChild).color === getComputedStyle(el).color
          )
        }, timestamp),
      )
      await tool.locator('.tooloutput button').click()
      assert.equal(await p.evaluate(() => window.copied), clean)
      if (i === 2) await snap('terminal')
      await tool.locator('summary').click()
    }
    console.log('ANSI logs, process status, plain clipboard and literal markup OK')
    await group('/other').locator('.session').click()
    await p.locator('.workspaceCrumb[title="/other"]').waitFor()
    console.log('Workspace grouping, search, add, validation and reopen OK')
    // The last completed context remains in history while a much larger
    // tool response is being prefilled. Live polling must not overwrite it.
    const completed = { usage: { prompt_tokens: 3066, completion_tokens: 179, total_tokens: 3245 } }
    streaming = { status: 'working', events: [{ id: 1, kind: 'context', data: completed }] }
    const panel = p.locator('.inspector')
    const contextTotal = (n) => panel.getByText(n + ' / 32.8k', { exact: true }).waitFor()
    await contextTotal('3,245')
    const live = (n) => ({
      status: 'thinking',
      decode_tps: 87.25,
      live_context: {
        live: true,
        parts: { tool: 12449 },
        usage: { prompt_tokens: 15694, completion_tokens: n, total_tokens: 15694 + n },
      },
    })
    streaming = live(0)
    await contextTotal('15,694')
    await panel.getByText('12,449', { exact: true }).waitFor()
    await panel.getByText(/Current inference/).waitFor()
    streaming = live(17)
    await contextTotal('15,711')
    await panel.getByText('Current generation').waitFor()
    streaming = { status: 'thinking', decode_tps: 87.25 }
    await contextTotal('3,245')
    await panel.getByText(/Last inference/).waitFor()
    console.log('Live context during prefill, generation and cancellation OK')
    await p.getByText('Settings', { exact: true }).first().click()
    await p.locator('.modelEntry').first().waitFor()
    assert.equal(await p.locator('.modelEntry button').count(), 1)
    await p.getByText('62.0 GiB available after unload').waitFor()
    library.engram_suggested_mib = 8192
    library.dspark_tokens = 5
    library.active_draft = 'DSpark.gguf'
    await p.getByRole('button', { name: 'Rescan models' }).click()
    await p.getByRole('button', { name: 'Load all into RAM' }).waitFor()
    await p.getByText(/DSpark supports greedy decoding/).waitFor()
    library.engram_preloaded_bytes = 103 * 2 ** 30
    await p.getByRole('button', { name: 'Rescan models' }).click()
    await p.getByText(/All Engram weights preloaded into RAM · 103.0 GiB/).waitFor()
    assert.equal(await p.getByRole('button', { name: 'Load all into RAM' }).count(), 0)
    await p.getByRole('button', { name: /Switch to on-demand cache/ }).click()
    await p.getByRole('button', { name: 'Cancel' }).click()
    delete library.engram_preloaded_bytes
    delete library.engram_suggested_mib
    delete library.dspark_tokens
    delete library.active_draft
    library.metal = true
    await p.getByRole('button', { name: 'Rescan models' }).click()
    await p.getByText('Metal memory budget').waitFor()
    assert.equal(await p.getByText(/GPU capacity unavailable/).count(), 0)
    await p.getByText('Add model cache folder', { exact: true }).click()
    await p.locator('.library form input').fill('/models')
    await click('.library form button')
    await p.getByText('/models', { exact: true }).waitFor()
    await p.getByRole('button', { name: 'Remove from discovery' }).click()
    await p.getByText('/models', { exact: true }).waitFor({ state: 'detached' })
    await p.getByRole('tab', { name: /Hugging Face/ }).click()
    for (const name of ['Restart', 'Stop', 'Switch']) {
      await p.getByRole('button', { name, exact: true }).click()
      await p.locator('dialog').waitFor()
      assert.match(await p.locator('dialog').innerText(), /interrupts active inference and agent turns and cancels pending approvals/)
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
    loading = { loaded: 20, total: 40 }
    const progress = p.locator('.loadingProgress')
    await progress.getByText('Loading model layers').waitFor()
    loading = { loaded: 40, total: 40, engram: { loaded: 2 ** 30, total: 4 * 2 ** 30 } }
    await progress.getByText('Loading Engram into RAM').waitFor()
    assert.match(await progress.innerText(), /1.0 GiB \/ 4.0 GiB · 25.0%/)
    assert.equal(await progress.locator('progress').evaluate((bar) => bar.position), 0.25)
    loading.engram.loaded *= 3
    await progress.getByText(/75.0%/).waitFor()
    state.instance = 'after-switch'
    loading = null
    await progress.waitFor({ state: 'detached' })
    await p.locator('.modelServer [role=status]').waitFor({ state: 'detached' })
    console.log('Model library, switch progress and reconnect checks OK')
    await p.getByText('Statistics', { exact: true }).first().click()
    const midnight = p.locator('.traffic .plot text').filter({ hasText: /^00:00$/ })
    await midnight.waitFor()
    await midnight.locator('..').locator('rect').first().hover()
    await p.locator('.traffic .tip b').getByText('00:00 GMT+8', { exact: true }).waitFor()
    await snap('local-time')
    await p.getByRole('button', { name: '7 days', exact: true }).click()
    await p
      .locator('.traffic .plot text')
      .filter({ hasText: /^Jan 1$/ })
      .waitFor()
    await logsOpen()
    await p.locator('.logEntry').first().waitFor()
    assert.equal(await p.locator('.logEntry time').first().textContent(), '00:00:00')
    console.log('Token volume axis, tooltip, local date and activity time agree')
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
    streaming = {
      status: 'working',
      events: [{ id: 3, kind: 'context', data: { usage: { total_tokens: 26500 } } }],
    }
    await p.locator('.sessionMetrics').getByText('Compaction threshold reached').waitFor()
    streaming = { status: 'compacting', compacting_tokens: 27000 }
    await p.locator('.status').filter({ hasText: 'Compacting context' }).waitFor()
    streaming = {
      status: 'thinking',
      events: [{ id: 4, kind: 'compaction', data: { before: 27000, after: 4000, fallback: true } }],
    }
    await p.getByText('Context compacted · 27,000 → 4,000 tokens · Used excerpts').waitFor()
    assert.equal(await p.locator('.sessionMetrics .compactHint').count(), 0)
    console.log('Compaction setting, threshold hint and timeline OK')
    const target = '/workspace/sibling/src/openai/models/layers/qwen4/qsa_attention.rs'
    streaming = {
      status: 'approval',
      approval: 'outside-edit',
      events: [{
        id: 5, kind: 'call', ts: Date.now(),
        data: {
          ticket: 'outside-edit', pending: true, id: 'edit', local_target: target,
          call: { name: 'edit_file', args: { path: '../workspace/sibling/src/openai/models/layers/qwen4/qsa_attention.rs', old: 'A', new: 'B' } },
        },
      }],
    }
    const prompt = p.locator('.permission')
    await prompt.getByText('Allow access outside the session folder?').waitFor()
    assert.equal(await prompt.locator('code').textContent(), target)
    assert(await prompt.evaluate((el) => el.scrollWidth <= el.clientWidth))
    await prompt.getByRole('button', { name: 'Deny' }).waitFor()
    await prompt.getByRole('button', { name: 'Approval options' }).click()
    await prompt.getByText('Allow for this session').waitFor()
    await prompt.getByRole('button', { name: 'Approval options' }).click()
    const approval = p.waitForRequest((r) => r.url().endsWith('/session3/approve'))
    await prompt.getByRole('button', { name: 'Allow once' }).click()
    assert.deepEqual((await approval).postDataJSON(), { approval: 'outside-edit', allow: true, scope: 'once' })
    streaming = { status: 'working' }
    console.log('External edit approval and absolute target on mobile OK')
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
    await p.getByTitle('新建会话 · /other', { exact: true }).click()
    await click('.beneath .cwd')
    assert.match(await directoryHelp.textContent(), /保留“\.”.*子目录.*添加工作区/)
    await p.locator('dialog select[name=executor]').selectOption('remote')
    assert.match(await directoryHelp.textContent(), /远程执行器的根目录/)
    await click('dialog .primary')
    await p.getByRole('button', { name: '联网搜索' }).waitFor()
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
