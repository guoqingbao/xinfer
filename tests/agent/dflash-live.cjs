// Live Metal/CUDA smoke test for a disposable loopback Agent server.
// The target must have a compatible draft in the model library.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const url = process.env.XINFER_AGENT_URL
assert(url?.startsWith('http://127.0.0.1:') && url.includes('#token='), 'Use a private loopback URL')
const root = fs.realpathSync(process.env.AGENT_TEST_ROOT)
const marker = fs.readFileSync(path.join(root, 'marker.txt'), 'utf8').trim()
const output = process.env.SCREENSHOTS
const mode = process.argv[2] || 'enable'
assert(['baseline', 'enable', 'active'].includes(mode))
assert(marker.length > 0)
const expectedDraft = mode === 'baseline' ? null : fs.realpathSync(process.env.AGENT_DRAFT_PATH)
const log = process.env.AGENT_SERVER_LOG
;(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
  const p = await browser.newPage({ locale: 'en-US', viewport: { width: 1440, height: 960 } })
  const errors = []
  p.on('pageerror', (error) => errors.push(error.message))
  p.setDefaultTimeout(30000)
  const snap = async (name) => {
    if (output) {
      await p.screenshot({
        path: path.join(output, mode + '-' + name + '.png'),
        animations: 'disabled',
      })
    }
  }
  const button = (name) => p.getByRole('button', { name, exact: true })
  try {
    await p.goto(url)
    await p.locator('.composer').waitFor()
    assert(!p.url().includes('#token='))
    assert.equal(fs.realpathSync(await p.locator('.beneath .cwd').getAttribute('title')), root)
    await p.getByText('Settings', { exact: true }).first().click()
    await p.locator('.modelEntry').first().waitFor()
    const server = p.locator('.modelServer')
    const active = server.getByText('DFlash2 active', { exact: true })
    console.log('Server:', await server.innerText())
    await snap('settings')
    if (mode === 'enable') {
      const selected = server.locator('.modelLine').filter({
        has: p.getByTitle(expectedDraft, { exact: true }),
      })
      await selected.getByRole('button', { name: 'Restart with DFlash2', exact: true }).click()
      const dialog = p.locator('dialog')
      await dialog.waitFor()
      const details = await dialog.innerText()
      console.log(details)
      assert.equal(await dialog.locator('code').last().innerText(), expectedDraft)
      await snap('confirmation')
      const restart = p.waitForResponse(
        (r) => r.url().endsWith('/api/server') && r.request().method() === 'POST',
      )
      await dialog.locator('.primary').click()
      assert((await restart).ok(), 'Agent rejected the restart')
      await server.locator('[role=status]').waitFor()
      console.log('Restart requested from Settings')
      await active.waitFor({ timeout: 180000 })
      await snap('active')
      console.log('Reconnected:', await server.innerText())
    }
    if (mode === 'baseline') assert.equal(await active.count(), 0)
    else {
      await active.waitFor()
      assert.equal(await server.locator('.draftOptions code').innerText(), expectedDraft)
    }
    await p.locator('.newsession').click()
    await p.locator('.composer').waitFor()
    await p.getByLabel('Permission mode').selectOption('read')
    if ((await button('Thinking').getAttribute('aria-pressed')) === 'true') {
      await button('Thinking').click()
    }
    await p.locator('.composer textarea').fill(
      'Use the read_file tool to read marker.txt in the current directory. Reply with just its complete contents verbatim. Do not use other tools.',
    )
    const offset = log && fs.statSync(log).size
    await button('Send').click()
    console.log('Sent read-only coding request')
    await p.locator('.answer').filter({ hasText: marker }).last()
      .or(p.locator('.event.error').last()).first().waitFor({ timeout: 240000 })
    assert.equal(await p.locator('.event.error').count(), 0, 'Agent reported an inference error')
    await p.locator('.composer .stop').waitFor({ state: 'hidden', timeout: 90000 })
    const group = p.locator('.toolgroup').last()
    const head = group.locator('.grouphead')
    if (await head.getAttribute('aria-expanded') === 'false') await head.click()
    const tool = group.locator('.tool').filter({ hasText: 'read_file' }).first()
    await tool.locator('summary .ok').waitFor()
    await tool.locator('summary').click()
    await tool.locator('.tooloutput').filter({ hasText: marker }).waitFor()
    assert.equal((await p.locator('.answer .markdown').last().innerText()).trim(), marker)
    console.log('Tool group:', await group.innerText())
    console.log('Response:', await p.locator('.answer').last().innerText())
    console.log('Metrics:', await p.locator('.sessionMetrics').innerText())
    await snap('result')
    if (log) {
      const chunks = []
      for await (const chunk of fs.createReadStream(log, { start: offset })) chunks.push(chunk)
      const lines = Buffer.concat(chunks).toString()
      const stats = [...lines.matchAll(/DFlash2 Stats: acceptance_rate=[\d.]+% accepted=(\d+)\/(\d+) steps=(\d+)/g)]
      assert.equal(stats.length > 0, mode !== 'baseline', 'Unexpected verification activity')
      const sum = (column) => stats.reduce((total, match) => total + Number(match[column]), 0)
      console.log('Verification:', { steps: sum(3), accepted: sum(1), proposed: sum(2) })
    }
    assert.deepEqual(errors, [])
  } catch (err) {
    console.log((await p.locator('body').innerText()).slice(-1200))
    await snap('failure')
    throw err
  } finally {
    await browser.close()
  }
})().catch((e) => {
  console.error(e.message.replace(/#token=[A-Za-z0-9_-]+/g, '#token=[redacted]').slice(0, 550))
  process.exitCode = 1
})
