import React, { useState, useRef, useEffect, useLayoutEffect } from 'react'
import { cacheRate } from './activity.mjs'
import { terminalOutput } from './terminal.mjs'
import { WorkspaceList } from './workspaces'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  Gauge,
  Database,
  Plus,
  TextSearch,
  Terminal,
  PanelLeft,
  PanelRight,
  ChevronDown,
  ChevronRight,
  ArrowUp,
  ArrowRight,
  MessagesSquare,
  Square,
  Settings2,
  Settings,
  Monitor,
  FolderOpen,
  ChartNoAxesCombined,
  ExternalLink,
  History,
  Trash2,
  FilePenLine,
  FileCode2,
  GitBranch,
  Search,
  Check,
  SlidersHorizontal,
  Command,
  Brain,
  ScanSearch,
  Bug,
  CodeXml,
  BookOpen,
  ShieldCheck,
  X,
  CornerDownLeft,
  LoaderCircle,
  SquareTerminal,
  ShieldAlert,
  Globe,
  FileText,
  SquarePen,
  Menu,
  Route,
  Box,
  MoreHorizontal,
  ClipboardList,
  Circle,
  CircleCheck,
  CircleDot,
  CircleSlash,
} from 'lucide-react'
import {
  api,
  Language,
  useT,
  IconButton,
  CopyButton,
  Mode,
  ModeInfo,
  Logo,
  Diff,
  Changes,
  RevisionKind,
  Markdown,
  Modal,
  timestamp,
  usePoll,
  base,
  num,
  short,
  size,
  pct,
} from './lib'
import { Inspector, Review, KV } from './inspector'
import { Logs } from './activity'
import { Settings as Preferences, Stats } from './pages'
import { addPromptUsage, fileRevisions, latestTodos, timeline, todoItems } from './timeline.mjs'
import './app.css'

function preference(key, initial) {
  const [value, set] = useState(() => localStorage.getItem(key) || initial)
  return [
    value,
    (v) => {
      localStorage.setItem(key, v)
      set(v)
    },
  ]
}
function App() {
  const [lang, setLang] = preference('language', navigator.language.startsWith('zh') ? 'zh' : 'en')
  const [theme, setTheme] = preference('theme', 'system')
  const t = (a, b) => (lang === 'zh' ? b : a)
  useEffect(() => {
    let media = matchMedia('(prefers-color-scheme: dark)')
    const apply = () =>
      (document.documentElement.dataset.theme =
        theme === 'system' ? (media.matches ? 'dark' : 'light') : theme)
    apply()
    media.addEventListener('change', apply)
    document.documentElement.lang = lang
    return () => media.removeEventListener('change', apply)
  }, [lang, theme])
  return (
    <Language.Provider value={t}>
      <Home {...{ theme, setTheme, lang, setLang }} />
    </Language.Provider>
  )
}
// The startup router deliberately returns 503 until inference is ready.
// Its public runtime response contains only aggregate progress counters.
function LoadingProgress() {
  const t = useT()
  const [status, setStatus] = useState(null)
  usePoll(async (stale) => {
    const response = await fetch('/api/runtime', {
      cache: 'no-store',
      headers: { Authorization: 'Bearer ' + sessionStorage.getItem('access') },
    })
    const value = response.status === 503 ? await response.json() : null
    if (!stale()) setStatus(value)
  }, 1000)
  const { loaded, total } = status?.engram ?? status ?? {}
  if (!(total > 0)) return null
  const complete = loaded >= total
  const label = complete
    ? t('Starting the inference API', '正在启动推理服务')
    : status.engram
      ? t('Loading Engram into RAM', '正在将 Engram 载入内存')
      : t('Loading model layers', '正在加载模型层')
  return (
    <section className="loadingProgress" role="status">
      <div>
        <strong>{label}</strong>
        {!complete && <span>
          {status.engram ? (loaded ? size(loaded) : '0 GiB') + ' / ' + size(total) : loaded + ' / ' + total}
          {' · '}{pct(loaded, total)}
        </span>}
      </div>
      <progress aria-label={label} value={complete ? undefined : loaded} max={total} />
    </section>
  )
}

function Home(prefs) {
  const t = useT()
  const [db, setDb] = useState(null),
    [locked, lock] = useState(false),
    [page, go] = useState('agent'),
    [id, select] = useState(sessionStorage.getItem('session') || ''),
    [range, setRange] = useState('day'),
    [stats, setStats] = useState({}),
    [error, notify] = useState(''),
    [drawer, setDrawer] = useState(false),
    [offline, setOffline] = useState(false)
  useEffect(() => {
    const fn = () => lock(true)
    window.addEventListener('locked', fn)
    return () => window.removeEventListener('locked', fn)
  }, [])
  useEffect(() => {
    if (error) {
      const tid = setTimeout(() => notify(''), 5500)
      return () => clearTimeout(tid)
    }
  }, [error])
  // Ignore state polls that started before a successful deletion.
  const historyVersion = useRef(0)
  async function refresh() {
    const version = historyVersion.current
    try {
      const v = await api('state')
      if (version !== historyVersion.current) return
      setDb(v)
      setOffline(false)
    } catch {
      setOffline(true)
    }
  }
  usePoll(refresh, locked ? 0 : 3000, [locked])
  usePoll(
    async (stale) => {
      if (!locked && db) {
        const tz = Intl.DateTimeFormat().resolvedOptions().timeZone
        const r = await api('stats?' + new URLSearchParams({ range, tz }))
        if (!stale()) setStats({ ...r, range })
      }
    },
    locked ? 0 : 2200,
    [range, locked, !!db],
  )
  function navigate(p) {
    go(p)
    setDrawer(false)
  }
  function open(s) {
    select(s)
    sessionStorage.setItem('session', s)
    navigate('agent')
  }
  const session = db?.sessions.find((s) => s.id === id)
  const [generation, next] = useState(0)
  const [draftRoot, setDraftRoot] = useState(null)
  const workspace = session?.workspace || draftRoot || db?.root
  const create = (root = workspace) => {
    setDraftRoot(root)
    open('')
    next((x) => x + 1)
  }
  const [deleteId, confirmDelete] = useState(null)
  const target = db?.sessions.find((s) => s.id === deleteId)
  function removed(deleted) {
    historyVersion.current++
    setDb((prev) => ({ ...prev, sessions: prev.sessions.filter((s) => s.id !== deleted) }))
    if (id === deleted) {
      setDraftRoot(workspace)
      select('')
      sessionStorage.removeItem('session')
    }
    confirmDelete(null)
    notify(t('Session deleted', '会话已删除'))
  }
  const nav = [
    ['agent', SquareTerminal, t('Agent', '智能体')],
    ['stats', ChartNoAxesCombined, t('Statistics', '统计')],
    ['logs', ClipboardList, t('Logs', '日志')],
  ]
  useEffect(() => {
    function shortcut(e) {
      if (document.querySelector('dialog[open]')) return
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        create()
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  })
  if (locked || !db)
    return (
      <div className="locked">
        <Logo hero />
        <h2>xInfer</h2>
        {locked ? (
          <form
            onSubmit={(e) => {
              e.preventDefault()
              sessionStorage.setItem(
                'access',
                new FormData(e.target).get('token').split('#token=').at(-1).trim(),
              )
              lock(false)
              refresh()
            }}
          >
            <p>
              {t(
                'Paste the private URL or token printed in your terminal.',
                '请粘贴终端中显示的私密链接或令牌。',
              )}
            </p>
            <input autoComplete="off" name="token" type="password" required placeholder="Access token" />
            <button className="primary full">{t('Open workspace', '打开工作区')}</button>
          </form>
        ) : offline ? (
          <>{t('Reconnecting…', '正在重新连接…')}<LoadingProgress /></>
        ) : (
          <LoaderCircle className="spin" />
        )}
      </div>
    )
  const common = { db, stats, notify, refresh }
  return (
    <div className={'shell ' + (drawer ? 'drawer' : '')}>
      {drawer && <div className="overlay" onClick={() => setDrawer(false)} />}
      <nav className="rail">
        <div className="brand">
          <Logo />
          xInfer
          <button
            className="newsession"
            title={t('New session', '新建会话') + ' (Ctrl/⌘ K)'}
            onClick={() => create()}
          >
            <Plus />
            {t('New session', '新建会话')}
          </button>
          <IconButton title={t('Close', '关闭')} onClick={() => setDrawer(false)}>
            <X />
          </IconButton>
        </div>
        <div className="railNav">
          {nav.map(([p, I, name]) => (
            <button
              className={'navitem ' + (page === p ? 'selected' : '')}
              key={p}
              onClick={() => navigate(p)}
            >
              <I />
              {name}
            </button>
          ))}
          <a
            className="navitem"
            href={`http://${location.hostname}:${db.chat_port}/`}
            target="_blank"
            rel="noreferrer"
          >
            <MessagesSquare />
            {t('Chat', '聊天')}
            <ExternalLink />
          </a>
        </div>
        <WorkspaceList
          {...{ db, workspace, drawer, create, open, refresh, confirmDelete }}
          active={page === 'agent' ? id : null}
        />
        <div className="railFooter">
          <button
            className={'navitem ' + (page === 'settings' ? 'selected' : '')}
            onClick={() => navigate('settings')}
          >
            <Settings />
            {t('Settings', '设置')}
          </button>
          <div className="host" title={db.model}>
            <i className={offline ? 'offline' : 'live'} />
            {offline ? t('Reconnecting', '正在重新连接') : t('Server online', '服务在线')}
          </div>
        </div>
      </nav>
      <div className="surface">
        <header className="topbar">
          <IconButton title={t('Navigation', '导航')} onClick={() => setDrawer(!drawer)}>
            <Menu />
          </IconButton>
          <div className="breadcrumb">
            {page === 'agent' ? (
              <>
                <FolderOpen />
                <span className="workspaceCrumb" title={workspace}>
                  {base(workspace)}
                </span>
                <ChevronRight />
                <b>{session?.title || t('New session', '新会话')}</b>
              </>
            ) : page === 'settings' ? (
              t('Settings', '设置')
            ) : (
              nav.find((n) => n[0] === page)?.[2]
            )}
          </div>
          <button className="model" title={db.model} onClick={() => navigate('stats')}>
            <Box />
            <span>{db.model}</span>
            <i className={offline ? 'offline' : 'live'} />
          </button>
        </header>
        {offline && <LoadingProgress />}
        {page === 'agent' && (
          <Agent
            key={(session?.id || 'new') + generation}
            {...{ ...common, session, workspace, open, confirmDelete }}
          />
        )}
        {page === 'stats' && <Stats {...{ ...common, range, setRange }} />}
        {page === 'logs' && <Logs db={db} />}
        {page === 'settings' && <Preferences {...{ ...common, ...prefs }} />}
      </div>
      {target && (
        <DeleteSession
          session={target}
          busy={!!db.jobs[target.id]}
          close={() => confirmDelete(null)}
          removed={removed}
        />
      )}
      {error && (
        <button className="toast" onClick={() => notify('')}>
          {error}
          <X />
        </button>
      )}
    </div>
  )
}
function DeleteSession({ session, busy, close, removed }) {
  const t = useT()
  const [deleting, setDeleting] = useState(false)
  const [error, setError] = useState('')
  const title = t('Delete session', '删除会话')
  async function submit() {
    setDeleting(true)
    try {
      await api('sessions/' + session.id, null, 'DELETE')
      removed(session.id)
    } catch (e) {
      setError(e.message)
      setDeleting(false)
    }
  }
  return (
    <Modal title={title} close={() => !deleting && close()}>
      <div className="note">
        <b>{session.title || base(session.cwd)}</b>
        <div>{session.cwd}</div>
        <time>{new Date(session.updated).toLocaleString(document.documentElement.lang)}</time>
      </div>
      <p>
        {t(
          'This permanently deletes the conversation and tool history. Project files stay unchanged.',
          '将永久删除对话和工具调用记录，项目文件不受影响。',
        )}
      </p>
      {(busy || error) && (
        <p className="bad" role="alert">
          {busy ? t('Stop the session before deleting it', '请先停止会话再删除') : error}
        </p>
      )}
      <div className="row deleteActions">
        <button className="secondary" disabled={deleting} onClick={close}>
          {t('Cancel', '取消')}
        </button>
        <button className="danger" disabled={busy || deleting} onClick={submit}>
          {deleting ? <LoaderCircle className="spin" /> : <Trash2 />}
          {title}
        </button>
      </div>
    </Modal>
  )
}
const SPEED_HOLD_MS = 5000

function NgramStatus({ job, last }) {
  const t = useT()
  const n = job.status ? job.ngram : last
  if (!n) return null
  const phase = n.prefill ? t('Prefill', '预填充') : t('Decode', '解码')
  const wait = n.wait_ms < 1000 ? n.wait_ms + ' ms' : (n.wait_ms / 1000).toFixed(1) + ' s'
  const title = [
    phase + ' · ' + cacheRate(n) + t(' hits', ' 命中'),
    t('Row hits', '命中行数') + ' · GPU ' + num(n.gpu_hits) + ' · CPU ' + num(n.hits),
    num(n.misses) + t(' misses', ' 行未命中') + ' · ' + num(n.evictions) + t(' evictions', ' 行被淘汰'),
    t('CPU rows in use', 'CPU 已用行数') + ' ' + num(n.used) + ' / ' + num(n.capacity),
    t('Runner wait', '推理等待') + ' ' + wait,
  ].join('\n')
  return (
    <span className={'decodeSpeed ngramStatus' + (job.status && n.waiting ? ' reading' : '')} title={title} aria-label={title}>
      <Database aria-hidden="true" />
      N-gram {n.misses ? short(n.misses) + t(' misses', ' 未命中') + ' · ' + wait : cacheRate(n)}
    </span>
  )
}

function DecodeSpeed({ job, last }) {
  const t = useT()
  const [held, setHeld] = useState(null)
  const live = job.decode_tps > 0 ? job.decode_tps : null
  const active = !!job.status
  const expiry = useRef()
  // Only a positive sample or a newly completed model step extends the
  // grace period. Tool and approval polls must not restart the clock.
  useEffect(() => {
    if (!active) {
      clearTimeout(expiry.current)
      setHeld(null)
      return
    }
    const step = job.events?.findLast((e) => e.kind === 'context' && e.data.decode_tps > 0)
    const remaining =
      live != null ? SPEED_HOLD_MS : step ? SPEED_HOLD_MS - Math.max(0, Date.now() - step.ts) : 0
    if (remaining > 0) {
      clearTimeout(expiry.current)
      setHeld(live ?? step.data.decode_tps)
      expiry.current = setTimeout(() => setHeld(null), remaining)
    }
  }, [job, active, live])
  useEffect(() => () => clearTimeout(expiry.current), [])
  const rate = active ? (live ?? held) : last
  const label =
    live != null
      ? t('Live decoding speed', '实时解码速度')
      : rate == null
        ? t('Waiting for decoded tokens', '等待解码')
        : active
          ? t('Most recent decoding speed', '最近的解码速度')
          : t('Average decoding speed of the last response', '上次回复的平均解码速度')
  return (
    <span className={'decodeSpeed' + (active && rate != null ? ' decoding' : '')} title={label}>
      <Gauge aria-hidden="true" />
      {!active && rate != null && t('Last ', '上次 ')}
      {rate == null ? '—' : rate.toFixed(1)} {t('tok/s', '词元/秒')}
    </span>
  )
}

function Agent({ db, session: s, workspace, refresh, stats, open, confirmDelete, notify }) {
  const t = useT(),
    [directoryExecutor, setDirectoryExecutor] = useState(null),
    [settings, configure] = useState(false),
    [revision, review] = useState(null)
  const [side, panel] = useState(window.innerWidth > 1080),
    [events, append] = useState([]),
    [job, setJob] = useState({}),
    [draft, write] = useState(''),
    [waiting, wait] = useState(false)
  const [prefs, setPrefs] = useState(
    s || {
      workspace,
      executor: 'local',
      cwd: '.',
      mode: 'smart',
      thinking: false,
      web: false,
      compact_percent: 80,
      max_continuous_tool_calls: 100,
      system: db.presets.Engineer,
    },
  )
  const id = s?.id,
    opts = s || prefs
  const compactPercent = opts.compact_percent ?? 80
  const remote = db.executors.find((e) => e.id === opts.executor)
  const [edit, setEdit] = useState(opts)
  const callLimit = Number(edit.max_continuous_tool_calls ?? 100)
  const validCallLimit = Number.isInteger(callLimit) && callLimit >= 1 && callLimit <= 4294967295
  const last = useRef(null),
    box = useRef(),
    area = useRef(),
    anchor = useRef(null),
    near = useRef(true)
  const [savedThrough, setSavedThrough] = useState(null)
  const [older, setOlder] = useState(false)
  const [historyFailed, setHistoryFailed] = useState(false)
  const [promptUsage, setPromptUsage] = useState(null)
  const [lastContext, setContext] = useState(null)
  const ctx = job.compacting_tokens
    ? { usage: { total_tokens: job.compacting_tokens } }
    : job.live_context ?? lastContext
  const usage = (100 * (ctx?.usage?.total_tokens || 0)) / db.limit
  const compactHint = t(`Auto-compact at ${compactPercent}%`, `达到 ${compactPercent}% 时自动压缩`)
  const ready = !id || savedThrough !== null
  const rows = React.useMemo(() => timeline(events, older), [events, older])
  const todos = React.useMemo(() => latestTodos(events), [events])
  const busy = !!job.status || waiting || !ready
  const adapters = db.lora ?? []
  const unavailable = !!opts.lora && !adapters.includes(opts.lora)
  const canSend = !waiting && ready && (job.status || !unavailable)
  const call = (suffix, body, method) => api('sessions/' + id + suffix, body, method)
  async function poll(stale) {
    if (!id) return
    const initial = last.current === null
    let data = await call(initial ? '?before=0' : '?after=' + last.current)
    if (stale()) return
    const batch = data.events
    // Catch up after a suspended tab without painting intermediate job states.
    while (data.more && data.events.length) {
      data = await call('?after=' + batch.at(-1).id)
      if (stale()) return
      batch.push(...data.events)
    }
    last.current = batch.at(-1)?.id ?? last.current ?? 0
    if (initial) {
      setSavedThrough(last.current)
      setOlder(!!data.older)
    }
    if (batch.length) append((list) => [...list, ...batch])
    // Older pages are already included in the initial usage snapshot.
    if (initial || batch.length) {
      setPromptUsage((previous) => addPromptUsage(initial ? data.earlier_usage : previous, batch))
    }
    const latest = batch.findLast((e) => ['context', 'compaction'].includes(e.kind))
    if (latest?.kind === 'compaction') {
      setContext({ compacted: true, usage: { total_tokens: latest.data.after } })
    } else if (latest || data.context) setContext(latest?.data ?? data.context)
    setJob({ ...data, events: batch })
  }
  usePoll(poll, id ? (job.status || waiting ? 320 : 1300) : 0, [id])
  // Show the newest page immediately, then fill in earlier messages while
  // live polling continues independently from the newest event ID.
  const firstId = events[0]?.id
  useEffect(() => {
    if (!id || !older || !firstId || historyFailed) return
    let cancelled = false
    async function loadEarlier() {
      try {
        const page = await call('?before=' + firstId)
        const el = box.current
        if (cancelled || !el) return
        if (!near.current) anchor.current = el.scrollHeight - el.scrollTop
        append((list) => [...page.events, ...list])
        setOlder(!!page.older && page.events.length > 0)
      } catch (e) {
        if (cancelled) return
        setHistoryFailed(true)
        notify(e.message)
      }
    }
    loadEarlier()
    return () => {
      cancelled = true
    }
  }, [id, firstId, older, historyFailed])
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    if (anchor.current !== null) {
      el.scrollTop = el.scrollHeight - anchor.current
      anchor.current = null
    } else if (near.current) el.scrollTop = el.scrollHeight
  }, [events, job.partial, job.approval, job.status])
  const change = async (patch) => {
    if (!s) {
      setPrefs({ ...prefs, ...patch })
      return
    }
    try {
      await call('', patch, 'PATCH')
      await refresh()
    } catch (e) {
      notify(e.message)
    }
  }
  async function send() {
    const message = draft.trim()
    if (!message || !canSend) return
    wait(true)
    let active = id
    try {
      if (!active) {
        const session = await api('sessions', prefs)
        active = session.id
      }
      await api('sessions/' + active + (job.status ? '/steer' : '/run'), { prompt: message })
      write('')
      near.current = true
      if (job.status) notify(t('Steering instruction sent', '已发送新指令'))
      if (!s) {
        await refresh()
        open(active)
      } else {
        setJob({ ...job, status: 'thinking', approval: null, decode_tps: null, ngram: null })
        refresh()
      }
    } catch (e) {
      notify(e.message)
      if (active && !id) {
        await refresh()
        open(active)
      }
    } finally {
      wait(false)
    }
  }
  const choose = (text) => {
    write(text)
    area.current?.focus()
  }
  const decision = async (allow, scope) => {
    try {
      await call('/approve', { approval: job.approval, allow, scope })
      setJob({ ...job, approval: null })
      if (scope === 'session') {
        await refresh()
        notify(t('Full access enabled for this session', '已为本会话启用完全访问'))
      }
    } catch (e) {
      notify(e.message)
    }
  }
  const settingsButton = (
    <IconButton
      title={t('Session settings', '会话设置')}
      onClick={() => {
        setEdit(opts)
        configure(true)
      }}
    >
      <SlidersHorizontal />
    </IconButton>
  )
  const executorName =
    opts.executor === 'local' ? t('Local', '本地') : remote?.name || t('Offline', '离线')
  const suggestions = [
    [
      Bug,
      t('Find a bug', '排查缺陷'),
      t(
        'Inspect the project, identify a reproducible bug, and propose a fix with a regression test.',
        '检查项目，找出可复现的缺陷，并提出修复方案和回归测试。',
      ),
    ],
    [
      GitBranch,
      t('Review changes', '审查变更'),
      t(
        'Review my working tree and staged changes for regressions. Give specific findings with file paths.',
        '审查工作区与暂存区，指出可能的回归问题及文件路径。',
      ),
    ],
    [
      BookOpen,
      t('Explore code', '理解代码'),
      t(
        'Explore this codebase and explain the main entry points and how to run its tests.',
        '探索这个项目，解释主要入口以及如何运行测试。',
      ),
    ],
  ]
  const composer = (
    <div className="composewrap">
      <div className="composer">
        <textarea
          rows="2"
          ref={area}
          placeholder={
            job.status
              ? t('Steer the running agent…', '在执行中发送新指令…')
              : t('Ask xInfer to build, debug, or review…', '让 xInfer 编写、调试或审查代码…')
          }
          value={draft}
          onChange={(e) => write(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              send()
            }
          }}
        />
        <div className="controls">
          <Mode
            value={opts.mode}
            disabled={busy}
            write={!remote || remote.write}
            change={(m) => {
              if (
                m !== 'full' ||
                confirm(
                  t(
                    'Allow automatic execution, including unrestricted local shell commands?',
                    '允许自动执行，包括不受限的本地命令？',
                  ),
                )
              )
                change({ mode: m })
            }}
          />
          <button
            disabled={busy}
            onClick={() => change({ thinking: !opts.thinking })}
            className={'chip ' + (opts.thinking ? 'active' : '')}
            aria-pressed={opts.thinking}
          >
            <Brain />
            {t('Thinking', '思考')}
          </button>
          <button
            disabled={busy}
            className={'chip webToggle' + (opts.web ? ' active' : '')}
            aria-label={t('Web search', '联网搜索')}
            aria-pressed={!!opts.web}
            title={opts.web ? t('Disable web search', '关闭联网搜索') : t('Enable web search via Exa', '通过 Exa 启用联网搜索')}
            onClick={() => change({ web: !opts.web })}
          >
            <Globe />
            <span>{t('Web', '联网')}</span>
          </button>
          {(adapters.length > 0 || unavailable) && (
            <label className={'chip loraPicker' + (opts.lora ? ' active' : '')}>
              LoRA
              <select
                aria-label={t('LoRA adapter', 'LoRA 适配器')}
                title={opts.lora || db.model}
                value={opts.lora || ''}
                disabled={busy}
                onChange={async (e) => {
                  wait(true)
                  await change({ lora: e.target.value })
                  wait(false)
                }}
              >
                <option value="">{t('Base model', '基础模型')}</option>
                {unavailable && <option disabled value={opts.lora}>{t('Unavailable', '不可用')} · {opts.lora}</option>}
                {adapters.map((name) => <option key={name} value={name}>{name}</option>)}
              </select>
              <ChevronDown />
            </label>
          )}
          {settingsButton}
          <div className="spacer" />
          {job.status && (
            <button
              className="stop"
              onClick={() => call('/stop', {}).catch((e) => notify(e.message))}
              title={t('Stop', '停止')}
            >
              <Square />
            </button>
          )}
          <button
            aria-label={job.status ? t('Steer', '引导') : t('Send', '发送')}
            className="send"
            disabled={!draft.trim() || !canSend}
            onClick={send}
          >
            {job.status ? (
              <>
                <Route />
                {t('Steer', '引导')}
              </>
            ) : (
              <ArrowUp />
            )}
          </button>
        </div>
      </div>
      <div className="row beneath">
        <div className="inline">
          <button onClick={() => setDirectoryExecutor(opts.executor)}>
            <Monitor />
            {executorName}
            <ChevronDown />
          </button>
          <button
            className="cwd"
            onClick={() => setDirectoryExecutor(opts.executor)}
            title={opts.cwd === '.' && opts.executor === 'local' ? workspace : opts.cwd}
          >
            <FolderOpen />
            {opts.cwd === '.' ? (opts.executor === 'local' ? base(workspace) : '.') : base(opts.cwd)}
          </button>
        </div>
        <div className="sessionMetrics">
          {id && <NgramStatus job={job} last={ctx?.ngram} />}
          {id && <DecodeSpeed job={job} last={ctx?.decode_tps} />}
          {ctx ? (
            <button onClick={() => panel(true)} title={compactHint}>
              {short(ctx.usage?.total_tokens)} / {short(db.limit)} {t('context', '上下文')}
              {usage >= compactPercent - 5 && job.status !== 'compacting' && (
                <span className="compactHint">
                  {usage >= compactPercent
                    ? t('Compaction threshold reached', '已达到压缩阈值')
                    : compactHint}
                </span>
              )}
            </button>
          ) : (
            <span className="hint">Shift + Enter {t('for newline', '换行')}</span>
          )}
        </div>
      </div>
    </div>
  )
  return (
    <div className={'agent ' + (s ? 'running' : 'welcome')}>
      <div className="chatpane">
        {!s ? (
          <div className="welcomecontent">
            <div className="art">
              <div className="orbit" />
              <div className="orbit b" />
              <Logo hero />
            </div>
            <h1>{t('What are we building?', '今天打算构建什么？')}</h1>
            <p>{t('Start a coding session in your workspace.', '在工作区开启新的编程会话。')}</p>
            {composer}
            <div className="suggestions">
              {suggestions.map(([I, l, p]) => (
                <button key={l} onClick={() => choose(p)}>
                  <I />
                  {l}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            <div className="row sessionhead">
              <button onClick={() => setDirectoryExecutor(opts.executor)}>
                <FolderOpen />
                {base(s.cwd)}
                <ChevronDown />
              </button>
              <div className="inline">
                {settingsButton}
                <IconButton title={t('Workspace panel', '工作区面板')} onClick={() => panel(!side)}>
                  <PanelRight />
                </IconButton>
              </div>
            </div>
            {!!todos.length && <TodoList items={todos} live />}
            <div
              className="timeline"
              aria-busy={!ready}
              ref={box}
              onScroll={(e) => {
                const el = e.target
                near.current = el.scrollHeight - el.scrollTop - el.clientHeight < 110
              }}
            >
              <div>
                {!ready && (
                  <div className="historyLoading">
                    <LoaderCircle className="spin" />
                    {t('Loading session…', '正在加载会话…')}
                  </div>
                )}
                {older &&
                  (historyFailed ? (
                    <button className="loadHistory" onClick={() => setHistoryFailed(false)}>
                      <History />
                      {t('Retry loading earlier messages', '重新加载更早的消息')}
                    </button>
                  ) : (
                    <div className="historyLoading">
                      <LoaderCircle className="spin" />
                      {t('Loading earlier messages…', '正在加载更早的消息…')}
                    </div>
                  ))}
                {rows.map((e, i) => {
                  const { data: d, activity } = e
                  const saved = e.id <= savedThrough
                  if (e.kind === 'tools')
                    return (
                      <ToolGroup
                        key={e.id}
                        saved={saved}
                        items={e.items}
                        active={i === rows.length - 1 && !!job.status && !job.partial}
                        approval={job.approval}
                        decision={decision}
                        review={review}
                      />
                    )
                  if (e.kind === 'user')
                    return (
                      <div className="user" data-saved={saved} key={e.id}>
                        {d.content}
                      </div>
                    )
                  if (e.kind === 'assistant' && d.content?.trim())
                    return (
                      <div className="answer" data-saved={saved} key={e.id}>
                        <div className="inline byline">
                          <Logo />
                          xInfer {d.phase === 'commentary' && t('· Progress', '· 进展')}
                          <time>{timestamp(e.ts)}</time>
                          <CopyButton text={d.content} />
                        </div>
                        <Markdown text={d.content} />
                        {activity && (
                          <div className="receipt">
                            {!activity.length ? (
                              t('No tools ran for this message', '本条消息未调用工具')
                            ) : (
                              <>
                                {' '}
                                {activity.filter((x) => !x.error).length} / {activity.length}{' '}
                                {t('tools succeeded', '工具成功')} ·{' '}
                                {changeCount(activity.flatMap(fileRevisions).length, t)}
                              </>
                            )}
                          </div>
                        )}
                      </div>
                    )
                  if (e.kind === 'compaction')
                    return (
                      <p className="event compactHint" key={e.id} role="status">
                        {t('Context compacted', '上下文已压缩')} · {num(d.before)} → {num(d.after)}{' '}
                        {t('tokens', '词元')}
                        {d.fallback && t(' · Used excerpts', ' · 已使用原文摘录')}
                      </p>
                    )
                  if (['error', 'stopped', 'git'].includes(e.kind))
                    return (
                      <p className={'event ' + e.kind} key={e.id}>
                        {d.message || d.output || t('Stopped', '已停止')}
                      </p>
                    )
                  return null
                })}
                {job.partial && (
                  <div className="answer">
                    <Markdown text={job.partial} />
                  </div>
                )}
                {job.status && (
                  <div className="status">
                    <Logo />
                    {job.status === 'compacting'
                      ? t('Compacting context', '正在压缩上下文')
                      : job.status === 'approval'
                        ? t('Waiting for your approval', '等待您的批准')
                        : job.status === 'working'
                          ? t('Running tool', '正在运行工具')
                          : job.partial
                            ? t('Writing', '生成中')
                            : t('Thinking', '思考中')}
                    <i />
                    <i />
                    <i />
                  </div>
                )}
              </div>
            </div>
            {composer}
          </>
        )}
      </div>
      {s && side && (
        <Inspector
          {...{
            session: s,
            db,
            refresh,
            stats,
            context: ctx,
            promptUsage,
            compacting: job.status === 'compacting',
            ready,
            tick: events.findLast((e) => e.id > savedThrough && (e.kind === 'tool' || e.kind === 'git'))
              ?.id,
            review,
            busy,
            notify,
          }}
          close={() => panel(false)}
        />
      )}
      {revision && <Review revision={revision} close={() => review(null)} />}
      {directoryExecutor && (
        <Modal title={t('Working directory', '工作目录')} close={() => setDirectoryExecutor(null)}>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              const data = Object.fromEntries(new FormData(e.target))
              const remote = db.executors.find((x) => x.id === data.executor)
              if (!s)
                setPrefs({ ...prefs, ...data, mode: remote && !remote.write ? 'read' : prefs.mode })
              setDirectoryExecutor(null)
            }}
          >
            <label>
              {t('Executor', '执行器')}
              <select
                name="executor"
                disabled={!!s}
                value={directoryExecutor}
                onChange={(e) => setDirectoryExecutor(e.target.value)}
              >
                <option value="local">{t('Local', '本地')}</option>
                {db.executors.map((e) => (
                  <option key={e.id} value={e.id}>
                    {e.name} · {e.addr}
                  </option>
                ))}
              </select>
            </label>
            <label>
              {t('Directory within the workspace', '工作区内的目录')}
              <input required name="cwd" readOnly={!!s} defaultValue={opts.cwd} aria-describedby="cwd-help" />
            </label>
            <div className="note" id="cwd-help">
              {directoryExecutor === 'local' ? (
                <>
                  <div>{t('Workspace root', '工作区根目录')} · <code>{workspace}</code></div>
                  {s
                    ? t(
                        'This session’s directory is fixed. To switch projects, start a new session in the other workspace.',
                        '此会话的工作目录已固定。要切换项目，请在其他工作区新建会话。',
                      )
                    : t(
                        'Keep “.” to use this folder, or enter a subfolder such as “src”. To use a folder outside this workspace, choose “Add workspace” in the sidebar.',
                        '保留“.”即可使用上面的根目录，也可以输入“src”等子目录。要使用此工作区以外的目录，请在侧栏选择“添加工作区”。',
                      )}
                </>
              ) : s ? (
                t(
                  'This session’s remote executor and directory are fixed. Start a new session to change them.',
                  '此会话的远程执行器和工作目录已固定。要更改它们，请新建会话。',
                )
              ) : (
                t(
                  'Keep “.” to use the remote executor’s root folder, or enter a subfolder on that machine.',
                  '保留“.”即可使用远程执行器的根目录，也可以输入该机器上根目录内的子目录。',
                )
              )}
            </div>
            <button className="primary full">
              {s ? t('Done', '完成') : t('Use directory', '使用此目录')}
            </button>
          </form>
        </Modal>
      )}
      {settings && (
        <Modal title={t('Session settings', '会话设置')} close={() => configure(false)}>
          {s && (
            <label>
              {t('Session title', '会话标题')}
              <input
                disabled={busy}
                value={edit.title}
                onChange={(e) => setEdit({ ...edit, title: e.target.value })}
              />
            </label>
          )}
          <div className="row">
            <strong>{t('System prompt', '系统提示')}</strong>
            <select
              disabled={busy}
              value={Object.keys(db.presets).find((k) => db.presets[k] === edit.system) || ''}
              onChange={(e) => setEdit({ ...edit, system: db.presets[e.target.value] })}
            >
              <option disabled value="">
                {t('Custom', '自定义')}
              </option>
              {Object.keys(db.presets).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </div>
          <textarea
            className="prompt"
            disabled={busy}
            value={edit.system}
            onChange={(e) => setEdit({ ...edit, system: e.target.value })}
          />
          <label className="compactSetting">
            <span className="row">
              {t('Auto-compact context at', '自动压缩上下文阈值')}
              <strong>{edit.compact_percent ?? 80}%</strong>
            </span>
            <input
              type="range"
              min="50"
              max="95"
              step="1"
              disabled={busy}
              value={edit.compact_percent ?? 80}
              onChange={(e) => setEdit({ ...edit, compact_percent: e.target.valueAsNumber })}
            />
            <span className="row tiny muted">
              <span>50%</span>
              <span>
                {num(Math.ceil((db.limit * (edit.compact_percent ?? 80)) / 100))} / {num(db.limit)}{' '}
                {t('tokens', '词元')}
              </span>
              <span>95%</span>
            </span>
          </label>
          <p className="small muted">
            {t(
              'Before the next model call, summarize earlier messages and tool results. The full transcript stays here.',
              '达到阈值后，下次调用模型前会自动总结早期消息和工具结果。完整记录仍可查看。',
            )}
          </p>
          <label>
            {t('Maximum consecutive tool calls before review', '检查进度前的最大连续工具调用次数')}
            <input
              type="number"
              min="1"
              max="4294967295"
              step="1"
              required
              disabled={busy}
              value={edit.max_continuous_tool_calls ?? 100}
              aria-invalid={!validCallLimit}
              onChange={(e) => setEdit({ ...edit, max_continuous_tool_calls: e.target.value })}
            />
          </label>
          <p className="small muted">
            {validCallLimit
              ? t(
                  'After this many calls, the agent finishes the batch and checks whether it can answer. Tools stay available and the count resets.',
                  '达到此次数后，智能体会完成当前批次并检查现有证据是否足以回答。工具仍可使用，计数从零开始。',
                )
              : t('Enter a whole number from 1 to 4,294,967,295.', '请输入 1 到 4,294,967,295 之间的整数。')}
          </p>
          <ModeInfo mode={opts.mode} />
          <div className="row">
            {s && (
              <button className="danger" disabled={busy} onClick={() => confirmDelete(s.id)}>
                <Trash2 />
                {t('Delete', '删除')}
              </button>
            )}
            <button
              className="primary"
              disabled={busy || !validCallLimit}
              onClick={async () => {
                await change({
                  title: edit.title,
                  max_continuous_tool_calls: callLimit,
                  system: edit.system,
                  compact_percent: edit.compact_percent ?? 80,
                })
                configure(false)
              }}
            >
              {t('Save settings', '保存设置')}
            </button>
          </div>
        </Modal>
      )}
    </div>
  )
}
function changeCount(n, t) {
  return t(n === 1 ? '1 change observed' : n + ' changes observed', '检测到 ' + n + ' 处更改')
}

function Revision({ result, review }) {
  const t = useT()
  return (
    <button className="revision" onClick={() => review(result)}>
      <FileCode2 />
      <span>{result.path || t('View revision', '查看更改')}</span>
      <RevisionKind kind={result.kind} />
      {result.diff && <Changes diff={result.diff} />}
      <ChevronRight />
    </button>
  )
}

function ToolGroup({ items, saved, active, approval, decision, review }) {
  const t = useT()
  const [expanded, toggle] = useState(false)
  const last = items.at(-1)
  const current = active && !last.result ? last : null
  const waiting = current && current.d.ticket === approval
  const changes = items.flatMap((x) => fileRevisions(x.result))
  const failed = items.filter((x) => x.result?.error && !x.result.skipped).length
  const skipped = items.filter((x) => x.result?.skipped).length
  const incomplete = !active && !last.result
  const { name, args } = last.d.call
  const detail = args.command || args.url || args.pattern || args.path || args.query || args.action
  const label = waiting
    ? t('Awaiting approval', '等待批准')
    : active
      ? t('Working', '执行中')
      : incomplete
        ? t('Interrupted', '已中断')
        : t('Tool activity', '工具记录')
  return (
    <div className={'toolgroup' + (active ? ' livegroup' : '')} data-saved={saved}>
      <button className="grouphead" aria-expanded={expanded} onClick={() => toggle(!expanded)}>
        {waiting ? <ShieldCheck /> : active ? <LoaderCircle className="spin" /> : <Terminal />}
        <strong>{label}</strong>
        <span className="toolcount">
          {items.length} {t(items.length === 1 ? 'tool call' : 'tool calls', '次工具调用')}
        </span>
        <span className="groupdetail">
          {active
            ? name + (detail ? ' · ' + detail : '')
            : changes.length
              ? changeCount(changes.length, t)
              : null}
        </span>
        {!!skipped && (
          <small>
            {skipped} {t('skipped', '已跳过')}
          </small>
        )}
        {!!failed && (
          <small className="bad">
            {failed} {t('failed', '失败')}
          </small>
        )}
        <ChevronDown />
      </button>
      {expanded && (
        <div className="groupbody">
          {items.map((item) => (
            <Tool
              key={item.id}
              d={item.d}
              result={item.result}
              decision={decision}
              review={review}
              approved={item.decision}
              scope={item.scope}
              busy={current === item}
              approval={!!waiting && current === item}
            />
          ))}
        </div>
      )}
      {!expanded && waiting && (
        <Tool key={current.id} d={current.d} approval busy decision={decision} review={review} />
      )}
      {!expanded && changes.map((change, i) => <Revision key={i} result={change} review={review} />)}
    </div>
  )
}
function ApprovalButtons({ decision }) {
  const t = useT()
  const [menu, show] = useState(false)
  const [sending, wait] = useState(false)
  const wrapper = useRef()
  const toggle = useRef()
  const choices = React.useId()
  async function choose(allow, scope = 'once') {
    if (sending) return
    wait(true)
    show(false)
    try {
      await decision(allow, scope)
    } finally {
      wait(false)
    }
  }
  useEffect(() => {
    if (!menu) return
    document.getElementById(choices)?.scrollIntoView({ block: 'nearest' })
    function close(e) {
      if (!wrapper.current?.contains(e.target)) show(false)
    }
    document.addEventListener('pointerdown', close)
    return () => document.removeEventListener('pointerdown', close)
  }, [menu])
  return (
    <div
      ref={wrapper}
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          show(false)
          toggle.current?.focus()
        }
      }}
    >
      <div className="inline">
        <button disabled={sending} className="secondary" onClick={() => choose(false)}>
          {t('Deny', '拒绝')}
        </button>
        <div className="allowSplit">
          <button className="primary" disabled={sending} onClick={() => choose(true)}>
            {t('Allow once', '允许一次')}
          </button>
          <button
            ref={toggle}
            className="primary"
            disabled={sending}
            aria-expanded={menu}
            aria-controls={choices}
            aria-label={t('Approval options', '批准选项')}
            onClick={() => show(!menu)}
          >
            <ChevronDown />
          </button>
        </div>
      </div>
      {menu && (
        <div id={choices} className="approvalOptions">
          <button disabled={sending} onClick={() => choose(true)}>
            <Check />
            <span>
              {t('Allow once', '允许一次')}
              <small>{t('Keep the current permission mode.', '保持当前权限模式。')}</small>
            </span>
          </button>
          <button disabled={sending} onClick={() => choose(true, 'session')}>
            <ShieldCheck />
            <span>
              {t('Allow for this session', '本会话始终允许')}
              <small>
                {t(
                  'Switch to Full access. Local files outside the workspace and shell commands will no longer require approval.',
                  '切换到完全访问。此后访问工作区外的本地文件及执行命令均无需批准。',
                )}
              </small>
            </span>
          </button>
        </div>
      )}
    </div>
  )
}
function TodoList({ items, live = false }) {
  const t = useT()
  const [open, setOpen] = useState(() => live && window.innerWidth > 800 && window.innerHeight >= 720)
  const list = useRef(null)
  const active = items.findIndex((item) => item.status === 'in_progress')
  useLayoutEffect(() => {
    if (!live || !open || active < 0) return
    const row = list.current.children[active]
    const top = row.offsetTop
    const bottom = top + row.offsetHeight
    if (top < list.current.scrollTop || bottom > list.current.scrollTop + list.current.clientHeight) {
      list.current.scrollTop = top
    }
  }, [live, open, active])
  const done = items.filter((item) => item.status === 'completed').length
  const total = items.filter((item) => item.status !== 'cancelled').length
  const status = {
    pending: [Circle, t('Pending', '待处理')],
    in_progress: [CircleDot, t('In progress', '进行中')],
    completed: [CircleCheck, t('Completed', '已完成')],
    cancelled: [CircleSlash, t('Cancelled', '已取消')],
  }
  const priority = { high: t('High', '高'), medium: t('Medium', '中'), low: t('Low', '低') }
  return (
    <details
      className={'todoList ' + (live ? 'liveTodos' : 'tool')}
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>
        <ClipboardList />
        <strong>{live ? t('Tasks', '任务') : t('Task update', '任务更新')}</strong>
        <small aria-live={live ? 'polite' : undefined}>
          {total
            ? t(`${done}/${total} done`, `已完成 ${done}/${total}`)
            : items.length
              ? t('Cancelled', '已取消')
              : t('Cleared', '已清空')}
        </small>
        <span>{!open && items[active]?.content}</span>
        <ChevronDown />
      </summary>
      <ul ref={list}>
        {items.map(({ content, status: state, priority: level }, i) => {
          const [Icon, label] = status[state]
          return (
            <li key={i} className={state}>
              <Icon aria-hidden="true" />
              <span>{content}</span>
              {Object.hasOwn(priority, level) && (
                <small className="todoPriority" title={t('Priority', '优先级')}>
                  {priority[level]}
                </small>
              )}
              <small>{label}</small>
            </li>
          )
        })}
      </ul>
    </details>
  )
}

function ToolOutput({ name, args, result }) {
  const t = useT()
  const terminal = ['run', 'start_process', 'process_status', 'stop_process'].includes(name)
  const { text, runs } = React.useMemo(() => {
    const raw = result.output ?? ''
    return terminal || /[\x1b\x9b\x9d]/.test(raw) ? terminalOutput(raw) : { text: raw }
  }, [terminal, result.output])
  return (
    <div className="tooloutput">
      <div className="row">
        <strong>{t('Result', '返回结果')}</strong>
        <CopyButton text={text} />
      </div>
      {['web_search', 'web_fetch'].includes(name) && !!result.sources?.length && (
        <nav className="webSources" aria-label={t('Sources', '来源')}>
          {result.sources.map(({ title, url }) => {
            let source
            try {
              source = new URL(url)
            } catch {
              return null
            }
            if (!['http:', 'https:'].includes(source.protocol) || source.username || source.password) return null
            return (
              <a key={url} href={source.href} target="_blank" rel="noopener noreferrer">
                {source.hostname} · {title}
              </a>
            )
          })}
        </nav>
      )}
      {name === 'read_file' && args.path?.endsWith('.md') && !result.error && !/^\d+: /.test(text) ? (
        <Markdown text={text} />
      ) : name === 'git' && args.action === 'diff' ? (
        <Diff diff={text} />
      ) : runs ? (
        <pre className="terminal">
          {runs.map((run, i) => (
            <span key={i} style={run.style}>
              {run.text}
            </span>
          ))}
        </pre>
      ) : (
        <pre>{text}</pre>
      )}
    </div>
  )
}

function Tool({ d, result, approval, decision, review, busy, approved, scope }) {
  const [open, setOpen] = useState(false)
  const t = useT(),
    { name, args } = d.call
  const todos = todoItems(result)
  if (todos) return <TodoList items={todos} />
  const shell = name === 'run' || name === 'start_process'
  const I =
    {
      read_file: FileText,
      write_file: FilePenLine,
      edit_file: FilePenLine,
      search: Search,
      glob: FolderOpen,
      web_search: Globe,
      web_fetch: Globe,
      run: Terminal,
      start_process: Terminal,
      process_status: Terminal,
      stop_process: Terminal,
      git: GitBranch,
      list_files: FolderOpen,
      todowrite: ClipboardList,
    }[name] || Box
  return (
    <div className={'tool ' + (approval ? 'pending' : '')}>
      <details open={approval || open} onToggle={(event) => setOpen(event.currentTarget.open)}>
        <summary>
          <I />
          <b>{name}</b>
          <span>
            {args.command || args.url || args.pattern || args.query || args.path || args.action || '.'}
            {args.start_line != null && ' · ' + t('line ', '行 ') + args.start_line}
            {args.offset != null && ' · ' + t('byte ', '字节 ') + args.offset}
            {name === 'read_file' && args.limit != null && ' · ' + args.limit + t(' lines', ' 行')}
          </span>
          {approved !== undefined && (
            <time>
              {scope === 'session'
                ? t('Session approved', '本会话已批准')
                : approved
                  ? t('Approved', '已批准')
                  : t('Denied', '已拒绝')}
            </time>
          )}
          {d.inspection && <time>{t('Read only', '只读')}</time>}
          {result?.skipped && <time>{t('Skipped', '已跳过')}</time>}
          {result ? (
            <>
              {result.error ? <ShieldAlert className="bad" /> : <Check className="ok" />}
              <time>{result.ms} ms</time>
            </>
          ) : busy ? (
            <LoaderCircle className="spin" />
          ) : (
            <MinusIcon />
          )}
          <ChevronDown />
        </summary>
        {(open || approval) && name !== 'todowrite' && (
          <pre>
            {Object.entries(args)
              .map(([k, v]) => k + '  ' + (typeof v === 'object' ? JSON.stringify(v) : v))
              .join('\n\n')}
          </pre>
        )}
        {open &&
          result &&
          (name === 'todowrite' && !result.error && !result.skipped ? (
            <p className="tooloutput muted">{t('Could not read this task update.', '无法读取此任务更新。')}</p>
          ) : (
            <ToolOutput name={name} args={args} result={result} />
          ))}
      </details>
      {approval && (
        <div className="permission">
          <strong>
            <ShieldCheck />
            {d.local_target
              ? t('Allow access outside the session folder?', '允许访问会话目录之外的路径？')
              : t('Allow this action?', '允许此次操作？')}
          </strong>
          {d.local_target && <p><code dir="ltr">{d.local_target}</code></p>}
          {shell && (
            <p>
              {t(
                'This command runs with your OS privileges, outside file tool restrictions.',
                '此命令以您的系统账户权限执行，不受文件工具限制。',
              )}
            </p>
          )}
          {name === 'start_process' && (
            <p>
              {t(
                'Runs in the background until stopped, the turn ends, or 15 minutes pass.',
                '在后台运行，直到手动停止、本轮结束或达到 15 分钟上限。',
              )}
            </p>
          )}
          <ApprovalButtons decision={decision} />
        </div>
      )}
      {fileRevisions(result).map((change, i) => <Revision key={i} result={change} review={review} />)}
    </div>
  )
}
function MinusIcon() {
  return <X />
}
createRoot(document.getElementById('root')).render(<App />)
