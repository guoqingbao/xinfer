import React, { useState, useEffect, useRef, useContext, createContext } from 'react'
import { X, Copy, Check, ChevronDown, FileCode2, GitBranch, ArrowRight, LockKeyhole } from 'lucide-react'
import { marked } from 'marked'
import DOMPurify from 'dompurify'

export const Language = createContext(null)
export const useT = () => useContext(Language)
export const num = (v) => Number(v || 0).toLocaleString()
export const short = (v) =>
  v >= 1000000
    ? (v / 1000000).toFixed(2) + 'M'
    : v >= 1000
      ? (v / 1000).toFixed(1) + 'k'
      : String(v || 0)
export const size = (v) =>
  !v ? '—' : v >= 1073741824 ? (v / 1073741824).toFixed(1) + ' GiB' : (v / 1048576).toFixed(0) + ' MiB'
export const pct = (a, b) => (b ? ((100 * a) / b).toFixed(1) + '%' : '0%')
export const timestamp = (ts) =>
  new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
export const base = (p) => p?.split('/').filter(Boolean).pop() || '.'
const token = new URLSearchParams(location.hash.slice(1)).get('token')
if (token) {
  sessionStorage.setItem('access', token)
  history.replaceState({}, '', location.pathname)
}
export async function api(path, body, method) {
  const r = await fetch('/api/' + path, {
    method: method || (body ? 'POST' : 'GET'),
    headers: {
      Authorization: 'Bearer ' + sessionStorage.getItem('access'),
      'Content-Type': 'application/json',
    },
    body: body ? JSON.stringify(body) : undefined,
  })
  if (r.status === 401) {
    window.dispatchEvent(new Event('locked'))
    throw Error('Access token required')
  }
  if (!r.ok) {
    const msg = await r.text()
    let error
    try {
      error = JSON.parse(msg).error
    } catch {}
    throw Error(error || msg || r.statusText)
  }
  return r.json()
}
export function usePoll(fn, ms, keys = []) {
  const ref = useRef(fn)
  ref.current = fn
  useEffect(() => {
    let ended = false,
      timer
    async function cycle() {
      try {
        await ref.current(() => ended)
      } catch (e) {
        console.warn(e.message)
      }
      if (!ended && ms) timer = setTimeout(cycle, document.hidden ? Math.max(ms, 4000) : ms)
    }
    cycle()
    return () => {
      ended = true
      clearTimeout(timer)
    }
  }, [ms, ...keys])
}
export function IconButton({ title, children, ...props }) {
  return (
    <button type="button" className="icon" aria-label={title} title={title} {...props}>
      {children}
    </button>
  )
}
export function CopyButton({ text }) {
  const t = useT(),
    [ok, set] = useState(false)
  return (
    <IconButton
      title={t('Copy', '复制')}
      onClick={async () => {
        // Browsers may disable the Clipboard API on LAN HTTP origins.
        try {
          await navigator.clipboard.writeText(text)
        } catch {
          window.prompt(t('Select and copy this text', '请选择并复制文本'), text)
          return
        }
        set(true)
        setTimeout(() => set(false), 1300)
      }}
    >
      {ok ? <Check /> : <Copy />}
    </IconButton>
  )
}
export function Modal({ title, close, children, wide = false }) {
  const t = useT(),
    ref = useRef()
  useEffect(() => {
    let d = ref.current
    d.showModal()
    return () => d.close()
  }, [])
  return (
    <dialog
      aria-label={title}
      className={wide ? 'wide' : ''}
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div>
        <div className="row modal-header">
          <h2>{title}</h2>
          <IconButton title={t('Close', '关闭')} onClick={close}>
            <X />
          </IconButton>
        </div>
        {children}
      </div>
    </dialog>
  )
}
export function Markdown({ text }) {
  const html = React.useMemo(
    () =>
      DOMPurify.sanitize(marked.parse(text || '', { breaks: true }), {
        USE_PROFILES: { html: true },
        FORBID_TAGS: [
          'img',
          'video',
          'audio',
          'style',
          'input',
          'form',
          'button',
          'source',
          'iframe',
          'object',
          'embed',
          'textarea',
        ],
        FORBID_ATTR: ['style', 'id', 'class', 'name'],
      }),
    [text],
  )
  return (
    <div
      className="markdown"
      onClick={(e) => {
        let a = e.target.closest('a')
        if (a) {
          e.preventDefault()
          if (/^https?:/.test(a.href)) window.open(a.href, '_blank', 'noopener,noreferrer')
        }
      }}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}
export function Diff({ diff }) {
  const t = useT()
  let a = 0,
    b = 0
  return (
    <div className="diff">
      {!diff ? (
        <p className="muted">{t('No text changes', '没有文本更改')}</p>
      ) : (
        diff.split('\n').map((s, i) => {
          const h = s.match(/^@@ -(\d+).*?\+(\d+)/)
          if (h) {
            a = +h[1]
            b = +h[2]
          }
          const meta = h || (!a && !b) || s.startsWith('diff --') || /^(index |--- |\+\+\+ )/.test(s)
          const type = meta ? 'hunk' : s.startsWith('+') ? 'added' : s.startsWith('-') ? 'removed' : ''
          return (
            <div key={i} className={type}>
              <i>{meta || type === 'added' ? '' : a++}</i>
              <i>{meta || type === 'removed' ? '' : b++}</i>
              <code>{s || ' '}</code>
            </div>
          )
        })
      )}
    </div>
  )
}
export function RevisionKind({ kind }) {
  const t = useT()
  if (kind === 'added') return <small className="ok">{t('Added', '新增')}</small>
  if (kind === 'deleted') return <small className="bad">{t('Deleted', '已删除')}</small>
  if (kind === 'modified') return <small className="muted">{t('Modified', '已修改')}</small>
  return null
}
export function Changes({ diff }) {
  const lines = diff?.split('\n') || []
  return (
    <span className="changes">
      <b>+{lines.filter((x) => x.startsWith('+') && !x.startsWith('+++')).length}</b>
      <em>−{lines.filter((x) => x.startsWith('-') && !x.startsWith('---')).length}</em>
    </span>
  )
}
export function Logo({ hero = false }) {
  return (
    <svg className={hero ? 'logo hero' : 'logo'} viewBox="0 0 60 60" fill="none" aria-hidden="true">
      {[0, 90, 180, 270].map((v, i) => (
        <g key={v} transform={'rotate(' + v + ' 30 30)'}>
          <path d="M29 27C18 27 10 20 9 9c11 1 18 9 20 18Z" fill="currentColor" />
          <path d="M21 3Q28 9 30 21Q33 9 39 3L30 1Z" fill="currentColor" opacity={0.32 + i * 0.13} />
        </g>
      ))}
      <circle fill="currentColor" cx="30" cy="30" r="4.2" />
    </svg>
  )
}
export function Mode({ value, change, disabled, write = true }) {
  const t = useT()
  return (
    <label className="chip">
      <LockKeyhole />
      <select
        aria-label={t('Permission mode', '权限模式')}
        value={value}
        disabled={disabled}
        onChange={(e) => change(e.target.value)}
      >
        {Object.entries({
          read: t('Read only', '只读'),
          smart: t('Smart', '智能'),
          ask: t('Ask to write', '写入前询问'),
          full: t('Full access', '完全访问'),
        }).map(([k, v]) => (
          <option key={k} value={k} disabled={!write && k !== 'read'}>
            {v}
          </option>
        ))}
      </select>
      <ChevronDown />
    </label>
  )
}
export function ModeInfo({ mode }) {
  const t = useT()
  return (
    <div className="note">
      {
        {
          read: t(
            'Inspect files and Git history. No writes or shell commands.',
            '仅查看文件和 Git 历史，禁止写入和命令。',
          ),
          smart: t(
            'Routine workspace and GPU checks run automatically. Approve the first edit per file each turn, other commands and each access outside the session folder.',
            '常规工作区和 GPU 检查自动执行。每轮首次写入每个文件、其他命令及每次访问会话目录之外的路径需批准。',
          ),
          ask: t('Approve every write, shell command and access outside the session folder.', '每次写入、执行命令及访问会话目录之外的路径都需批准。'),
          full: t(
            'Local tools can edit files outside the workspace and run shell commands with your OS account privileges without asking. Only use trusted projects.',
            '本地工具可直接编辑工作区外的文件，并以当前系统用户权限执行命令，无需批准。仅用于可信项目。',
          ),
        }[mode]
      }
    </div>
  )
}
