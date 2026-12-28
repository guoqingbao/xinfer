// Run only against a disposable local Metal or CUDA Agent. Restarts it twice.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const url = process.env.XINFER_AGENT_URL
const log = process.env.AGENT_SERVER_LOG
assert(url?.startsWith('http://127.0.0.1:') && url.includes('#token='))
assert(log, 'Set AGENT_SERVER_LOG to the dedicated server log')

// Use a known answer in each mode. A successful HTTP response alone does
// not catch corrupt cache reads after chunked prefill or many decode steps.
async function checkLongOutputs(request, api, model) {
  const complete = async (content, max_tokens) => {
    const reply = await request.post(api.href, {
      timeout: 240000,
      data: { model, temperature: 0, enable_thinking: false, max_tokens, messages: [{ role: 'user', content }] },
    })
    assert.equal(reply.status(), 200)
    const { choices, usage } = await reply.json()
    assert.equal(choices[0].finish_reason, 'stop')
    return { text: choices[0].message.content.trim(), usage }
  }
  const rows = Array.from({ length: 1000 }, (_, i) =>
    `Storage bin ${i}: standard components, status inspected and approved.`)
  rows[49] = 'The unique verification code for Project Lantern is MAPLE-6249.'
  rows[536] = 'The unique verification code for Project Tulip is RIDGE-3172.'
  const lookup = await complete(
    'Read the inventory carefully and answer the question at the end.\n' + rows.join('\n') +
      '\nWhat is the verification code for Project Lantern? Reply with only the exact verification code.',
    48,
  )
  assert(lookup.usage.prompt_tokens > 8192)
  assert.equal(lookup.text, 'MAPLE-6249')
  const count = await complete(
    'Count from 1 to 400 inclusive in ascending order, one integer at a time. Separate every number with a comma and a space. Do not skip any numbers. Output only the numbers, with no introduction, no ellipsis and no code block. Stop after 400.',
    2200,
  )
  assert(count.usage.completion_tokens > 1000)
  assert.deepEqual(count.text.split(/[,\s]+/), Array.from({ length: 400 }, (_, i) => String(i + 1)))
  console.log('Verified retrieval and count:', lookup.usage.prompt_tokens, count.usage.completion_tokens)
}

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
    const fp8 = (await panel.locator('.cacheOption small').innerText()).includes('FP8')
    const format = fp8 ? 'FP8' : 'Q8_0'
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
      await button((enabled ? 'Restart with ' : 'Restart without ') + format).click()
      await panel.getByRole('status').waitFor()
      await panel.getByRole('switch', { checked: enabled }).waitFor({ timeout: 180000 })
      await page.locator('.modelEntry').first().waitFor()
      assert.equal(await panel.locator('.modelNow b').innerText(), target)
      assert.deepEqual(await panel.locator('.draftOptions code').allTextContents(), draft)
      const [change] = changes.splice(0)
      assert(change.instance)
      assert.deepEqual(change, { instance: change.instance, confirmed: true, action: fp8 ? 'set_fp8' : 'set_q8_0', enabled })
      const lines = fs.readFileSync(log).subarray(offset).toString()
      assert(lines.includes('KV cache dtype: ' + (enabled ? (fp8 ? 'Fp8' : 'Q8_0') : 'Auto')))
      const api = new URL(url)
      api.port = String(Number(api.port) - 2)
      api.pathname = '/v1/chat/completions'
      api.hash = ''
      for (const path of ['/v1/usage', '/v1/usage?session_id=', '/v1/usage?session_id=previous-run']) {
        const status = await page.request.get(new URL(path, api).href)
        assert.equal(status.status(), 200)
        const usage = await status.json()
        assert.equal(usage.session_status, 'Idle')
        assert.equal(usage.token_used, 0)
        assert(usage.total_kv_cache_tokens > 0)
      }
      if (process.env.XINFER_LONG_KV_TEST === '1') await checkLongOutputs(page.request, api, target)
      const reply = await page.request.post(api.href, { data: {
        model: target, temperature: 0, max_tokens: 32,
        messages: [{ role: 'user', content: 'What is two plus three?' }],
      } })
      assert.equal(reply.status(), 200)
      assert((await reply.json()).usage.completion_tokens > 0)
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
