// Run against a loopback xInfer instance with a disposable --agent-root.
// This test only approves one named file write. It never approves a shell.
const { chromium } = require('playwright')
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const url = process.env.XINFER_AGENT_URL
assert(url?.startsWith('http://127.0.0.1:') && url.includes('#token='), 'Use a private loopback URL')
const root = fs.realpathSync(process.env.AGENT_TEST_ROOT)
const project = 'browser-app'
const local = (name) => path.join(root, project, name)
const snap = async (page, name) => {
  if (process.env.SCREENSHOTS)
    await page.screenshot({ path: path.join(process.env.SCREENSHOTS, name + '.png') })
}
;(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 930 } })
    const errors = []
    p.on('pageerror', (e) => errors.push(e.message))
    p.on('dialog', (d) =>
      /^Confirm Git operation · (stage note.txt|commit Save note|switch release)$/.test(
        d.message().trim(),
      )
        ? d.accept()
        : d.dismiss(),
    )
    p.setDefaultTimeout(60000)
    const click = (s) => p.locator(s).first().click()
    const send = async (t) => {
      await p.locator('.composer textarea').fill(t)
      await click('.send')
    }
    await p.goto(url)
    await p.locator('.composer').waitFor()
    assert(!p.url().includes('token='))
    const chat = new URL(await p.locator('a.navitem').getAttribute('href'))
    assert.equal(chat.hostname, new URL(url).hostname)
    assert.equal(+chat.port, +new URL(url).port - 1)
    assert.equal(chat.hash, '')
    for (const headers of [{}, { Authorization: 'Bearer invalid' }]) {
      const response = await p.request.get(new URL('/api/state', url).href, { headers })
      assert.equal(response.status(), 401)
    }
    const workspace = await p.evaluate(
      async () =>
        (
          await (
            await fetch('/api/state', {
              headers: { Authorization: 'Bearer ' + sessionStorage.getItem('access') },
            })
          ).json()
        ).root,
    )
    assert.equal(workspace, root)
    assert(!fs.existsSync(local('note.txt')) && !fs.existsSync(local('colour.txt')))
    await click('.beneath .cwd')
    await p.locator('input[name=cwd]').fill(project)
    await click('form .primary')
    await send('Use write_file to create colour.txt containing RED.')
    await p.locator('.permission').waitFor()
    const group = p.locator('.toolgroup').last()
    assert.equal(await group.locator('.grouphead').getAttribute('aria-expanded'), 'false')
    await group.locator('.grouphead').click()
    assert.equal(await group.locator('.permission').count(), 1)
    await group.locator('.grouphead').click()
    assert.equal(await group.locator('.permission').count(), 1)
    await snap(p, 'approval')
    await send('Cancel that action. Do not make any more tool calls. Respond only with CANCELLED.')
    await p.locator('.permission').waitFor({ state: 'hidden' })
    await p.getByText('CANCELLED', { exact: true }).first().waitFor()
    assert(!fs.existsSync(local('colour.txt')))
    console.log('Steering cancelled the write')
    await send(
      'New task. Please create note.txt in the project directory with a single line ALLOWED. Use write_file and confirm the result by reading it back.',
    )
    const pending = p.locator('.tool.pending')
    await pending.waitFor()
    assert.equal(await pending.locator('summary b').textContent(), 'write_file')
    assert.equal(await pending.locator('summary span').textContent(), 'note.txt')
    await pending.getByRole('button', { name: 'Approval options' }).click()
    await pending.getByRole('button', { name: /^Allow for this session/ }).waitFor()
    await pending.locator('.approvalOptions button').first().click()
    await p.locator('.revision').first().waitFor()
    assert.equal(fs.readFileSync(local('note.txt'), 'utf8').trim(), 'ALLOWED')
    await click('.revision')
    await p.locator('.diff').waitFor()
    await snap(p, 'note')
    await p.keyboard.press('Escape')
    await click('.files button[title=Stage]')
    await p.getByText('Commit staged', { exact: true }).click()
    await p.getByPlaceholder('Commit message').fill('Save note')
    await click('.inputrow .primary')
    await p.locator('.clean').waitFor()
    console.log('Committed the approved edit')
    await click('.branch')
    await p.locator('.branchrow').filter({ hasText: 'release' }).click()
    await p.locator('.branch').filter({ hasText: 'release' }).waitFor()
    assert(!fs.existsSync(local('note.txt')))
    console.log('Switched branches')
    await p.getByText('Statistics', { exact: true }).click()
    for (const period of ['7 days', '30 days', '12 weeks', '12 months']) {
      const response = p.waitForResponse(
        (r) => r.url().includes('/api/stats?range=') && r.status() === 200,
      )
      await p.getByText(period, { exact: true }).click()
      await response
    }
    await p.getByText('Logs', { exact: true }).click()
    await p.locator('.logs').waitFor()
    await p.getByText('Settings', { exact: true }).click()
    await p.getByText('Dark', { exact: true }).click()
    await p.locator('.settings select').selectOption('zh')
    await p.locator('html[lang=zh][data-theme=dark]').waitFor()
    assert.deepEqual(errors, [])
    console.log('Statistics, logs, dark mode and Chinese passed')
  } finally {
    await browser.close()
  }
})().catch((e) => {
  console.error(e.message.replace(/#token=[A-Za-z0-9_-]+/g, '#token=[redacted]').slice(0, 450))
  process.exitCode = 1
})
