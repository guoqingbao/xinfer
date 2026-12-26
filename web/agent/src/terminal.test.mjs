import test from 'node:test'
import assert from 'node:assert/strict'
import { terminalOutput } from './terminal.mjs'

test('tracing output keeps its timestamp, severity, module and message with independent styles', () => {
  const timestamp = '2026-12-26T01:31:19.580144Z'
  const { text, runs } = terminalOutput(
    `\x1b[2m${timestamp}\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mcandle_vllm\x1b[0m\x1b[2m:\x1b[0m Workspace memory reserve: 0.25 GB`,
  )
  assert.equal(text, timestamp + '  INFO candle_vllm: Workspace memory reserve: 0.25 GB')
  assert(runs[0].style.opacity < 1)
  assert(runs[2].style.color)
  assert.equal(runs[2].style.opacity, undefined)
  assert.deepEqual(runs.at(-1).style, {})
})

test('combined codes, selective resets, bright colors and truncated sequences', () => {
  const { text, runs } = terminalOutput('\x1b[1;93mwarn\x1b[22m!\x1b[39m done\x1b[3')
  assert.equal(text, 'warn! done')
  assert.equal(runs[0].style.fontWeight, 700)
  assert(runs[0].style.color)
  assert.deepEqual(runs[1].style, { color: runs[0].style.color })
  assert.deepEqual(runs[2].style, {})
  assert.deepEqual(terminalOutput('\x1b[48;2;1;2;3mtext').runs[0].style, {})
})

test('strip terminal side effects, preserve link labels, ordinary strings and Unicode', () => {
  const input =
    '\x1b]0;title\x07\x1b[?25l\x1b[2K加载\r\n\x1b]8;;https://example.org\x1b\\docs\x1b]8;;\x1b\\\t[32m\n'
  assert.equal(terminalOutput(input).text, '加载\ndocs\t[32m\n')
  assert.equal(terminalOutput('a\x9b32mb\x9b0mc\rprogress').text, 'abc\nprogress')
  assert.equal(terminalOutput('a\\x1b[32mb').text, 'a\\x1b[32mb')
})
