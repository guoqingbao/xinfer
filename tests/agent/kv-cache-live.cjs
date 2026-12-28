// Run only against a disposable local Metal Agent. Restarts it twice.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const url = process.env.XINFER_AGENT_URL
const log = process.env.AGENT_SERVER_LOG
assert(url?.startsWith('http://127.0.0.1:') && url.includes('#token='))
assert(log, 'Set AGENT_SERVER_LOG to the dedicated server log')

;(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
  try {
    const page = await browser.newPage({ locale: 'en-US', viewport: { width: 1280, height: 900 } })
    const errors = []
    const changes = []
    page.on('pageerror', (err) => errors.push(err.message))
    page.on('request', (req) => {
      if (new URL(req.url()).pathname === '/api/server') changes.push(req.postDataJSON())
    })
    await page.goto(url)
    await page.getByText('Settings', { exact: true }).first().click()
    const panel = page.locator('.modelServer')
    const toggle = panel.getByRole('switch', { name: 'Quantized KV cache' })
    await toggle.waitFor()
    await page.locator('.modelEntry').first().waitFor()
    const initial = (await toggle.getAttribute('aria-checked')) === 'true'
    const target = await panel.locator('.modelNow b').innerText()
    const draft = await panel.locator('.draftOptions code').allTextContents()
    const button = (name) => page.getByRole('button', { name, exact: true })
    for (const enabled of [!initial, initial]) {
      await toggle.click()
      await button('Cancel').click()
      assert.equal(await toggle.getAttribute('aria-checked'), String(!enabled))
      assert.equal(changes.length, 0)
      const offset = fs.statSync(log).size
      await toggle.click()
      await button(enabled ? 'Restart with Q8_0' : 'Restart without Q8_0').click()
      await panel.getByRole('status').waitFor()
      await panel.getByRole('switch', { checked: enabled }).waitFor({ timeout: 180000 })
      await page.locator('.modelEntry').first().waitFor()
      assert.equal(await panel.locator('.modelNow b').innerText(), target)
      assert.deepEqual(await panel.locator('.draftOptions code').allTextContents(), draft)
      const [change] = changes.splice(0)
      assert(change.instance)
      assert.deepEqual(change, { instance: change.instance, confirmed: true, action: 'set_q8_0', enabled })
      const lines = fs.readFileSync(log).subarray(offset).toString()
      assert(lines.includes('KV cache dtype: ' + (enabled ? 'Q8_0' : 'Auto')))
      console.log('Reconnected:', await toggle.innerText())
    }
    assert.deepEqual(errors, [])
  } finally {
    await browser.close()
  }
})().catch((e) => {
  console.error(e.message.replace(/#token=[A-Za-z0-9_-]+/g, '#token=[redacted]').slice(0, 550))
  process.exitCode = 1
})
