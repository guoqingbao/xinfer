import React, { useState, useRef, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  Plus,
  TextSearch,
  Terminal,
  PanelLeft,
  PanelRight,
  ChevronDown,
  ChevronRight,
  ArrowUp,
  ArrowRight,
  MessageCircle,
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
  Markdown,
  Modal,
  timestamp,
  usePoll,
  base,
  short,
} from './lib'
import { Inspector, Review, KV } from './inspector'
import { Settings as Preferences, Stats, Logs } from './pages'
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
  async function refresh() {
    try {
      const v = await api('state')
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
        let r = await api('stats?range=' + range)
        if (!stale()) setStats(r)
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
  const create = () => {
    open('')
    next((x) => x + 1)
  }
  const [query, filter] = useState('')
  const nav = [
    ['agent', SquareTerminal, t('Agent', '智能体')],
    ['stats', ChartNoAxesCombined, t('Statistics', '统计')],
    ['logs', ClipboardList, t('Logs', '日志')],
  ]
  useEffect(() => {
    function shortcut(e) {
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
          t('Reconnecting…', '正在重新连接…')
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
          xInfer<span>Workspace</span>
          <IconButton title={t('Close', '关闭')} onClick={() => setDrawer(false)}>
            <X />
          </IconButton>
        </div>
        <button className="newsession" onClick={create}>
          <Plus />
          {t('New session', '新建会话')}
          <kbd>⌘ K</kbd>
        </button>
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
        <a className="navitem" href={db.chat} target="_blank" rel="noreferrer">
          <MessagesSquare />
          {t('Chat', '聊天')}
          <ExternalLink />
        </a>
        <div className="rule" />
        <div className="row recent">
          <span>{t('SESSIONS', '会话')}</span>
          <Search />
        </div>
        <input
          className="search"
          placeholder={t('Find a session…', '搜索会话…')}
          value={query}
          onChange={(e) => filter(e.target.value)}
        />
        <div className="sessions">
          {db.sessions
            .filter((s) => (s.title + s.cwd).toLowerCase().includes(query.toLowerCase()))
            .map((s) => (
              <button
                key={s.id}
                className={'session ' + (page === 'agent' && id === s.id ? 'chosen' : '')}
                onClick={() => open(s.id)}
                title={s.title || s.cwd}
              >
                {db.jobs[s.id] ? (
                  db.jobs[s.id] === 'approval' ? (
                    <ShieldAlert />
                  ) : (
                    <LoaderCircle className="spin" />
                  )
                ) : (
                  <MessageCircle />
                )}
                <span>{s.title || base(s.cwd)}</span>
              </button>
            ))}
          {!db.sessions.length && (
            <p className="muted small">{t('Your sessions will appear here.', '会话将显示在这里。')}</p>
          )}
        </div>
        <button
          className={'navitem ' + (page === 'settings' ? 'selected' : '')}
          onClick={() => navigate('settings')}
        >
          <Settings />
          {t('Settings', '设置')}
        </button>
        <div className="host">
          <i className={offline ? 'offline' : 'live'} />
          <div>
            {offline ? t('Reconnecting', '正在重新连接') : t('Server online', '服务在线')}
            <div className="muted small">{db.model}</div>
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
                <SquareTerminal />
                {t('Agent', '智能体')}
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
        {page === 'agent' && (
          <Agent key={(session?.id || 'new') + generation} {...{ ...common, session, open, create }} />
        )}
        {page === 'stats' && <Stats {...{ ...common, range, setRange }} />}
        {page === 'logs' && <Logs />}
        {page === 'settings' && <Preferences {...{ ...common, ...prefs }} />}
      </div>
      {error && (
        <button className="toast" onClick={() => notify('')}>
          {error}
          <X />
        </button>
      )}
    </div>
  )
}
function Agent({ db, session: s, refresh, stats, open, create, notify }) {
  const t = useT(),
    [show, setShow] = useState(false),
    [settings, configure] = useState(false),
    [revision, review] = useState(null)
  const [side, panel] = useState(window.innerWidth > 1080),
    [events, append] = useState([]),
    [job, setJob] = useState({}),
    [draft, write] = useState(''),
    [waiting, wait] = useState(false)
  const [prefs, setPrefs] = useState(
    s || { executor: 'local', cwd: '.', mode: 'smart', thinking: false, system: db.presets.Engineer },
  )
  const id = s?.id,
    opts = s || prefs
  const remote = db.executors.find((e) => e.id === opts.executor)
  const [edit, setEdit] = useState(opts)
  const last = useRef(0),
    box = useRef(),
    area = useRef(),
    near = useRef(true)
  const ctx = events.findLast((e) => e.kind === 'context')?.data
  const busy = !!job.status || waiting
  const call = (suffix, body, method) => api('sessions/' + id + suffix, body, method)
  async function poll(stale) {
    if (!id) return
    const data = await call('?after=' + last.current)
    if (stale()) return
    if (data.events.length) {
      last.current = data.events.at(-1).id
      append((list) => [...list, ...data.events])
    }
    setJob(data)
  }
  usePoll(poll, id ? (job.status || waiting ? 320 : 1300) : 0, [id])
  useEffect(() => {
    if (near.current && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [events, job.partial, job.approval])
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
    if (!message || waiting) return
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
        setJob({ ...job, status: 'thinking', approval: null })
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
  const decision = async (allow) => {
    try {
      await call('/approve', { approval: job.approval, allow })
      setJob({ ...job, approval: null })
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
            disabled={!draft.trim() || waiting}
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
          <button onClick={() => setShow(true)}>
            <Monitor />
            {executorName}
            <ChevronDown />
          </button>
          <button
            className="cwd"
            onClick={() => setShow(true)}
            title={opts.cwd === '.' ? db.root : opts.cwd}
          >
            <FolderOpen />
            {opts.cwd === '.' ? (opts.executor === 'local' ? base(db.root) : '.') : base(opts.cwd)}
          </button>
        </div>
        {ctx ? (
          <button onClick={() => panel(true)}>
            {short(ctx.usage?.total_tokens)} / {short(db.limit)} {t('context', '上下文')}
          </button>
        ) : (
          <span className="hint">Shift + Enter {t('for newline', '换行')}</span>
        )}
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
              <button onClick={() => setShow(true)}>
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
            <div
              className="timeline"
              ref={box}
              onScroll={(e) => {
                const el = e.target
                near.current = el.scrollHeight - el.scrollTop - el.clientHeight < 110
              }}
            >
              <div>
                {events.map((e, i) => {
                  const d = e.data
                  const activity =
                    e.kind === 'assistant' && !d.tool_calls
                      ? events
                          .slice(events.slice(0, i).findLastIndex((x) => x.kind === 'user') + 1, i)
                          .filter((x) => x.kind === 'tool')
                      : null
                  if (e.kind === 'user')
                    return (
                      <div className="user" key={e.id}>
                        {d.content}
                      </div>
                    )
                  if (e.kind === 'assistant' && d.content?.trim())
                    return (
                      <div className="answer" key={e.id}>
                        <div className="inline byline">
                          <Logo />
                          xInfer <time>{timestamp(e.ts)}</time>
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
                                {activity.filter((x) => !x.data.error).length} / {activity.length}{' '}
                                {t('tools succeeded', '工具成功')} ·{' '}
                                {activity.filter((x) => x.data.diff).length}{' '}
                                {t('file revisions', '文件修订')}
                              </>
                            )}
                          </div>
                        )}
                      </div>
                    )
                  if (e.kind === 'call')
                    return (
                      <Tool
                        key={e.id}
                        d={d}
                        result={
                          events.slice(i + 1, i + 4).find((x) => x.kind === 'tool' && x.data.id === d.id)
                            ?.data
                        }
                        approval={d.ticket === job.approval}
                        decision={decision}
                        review={review}
                        busy={busy}
                      />
                    )
                  if (['error', 'stopped', 'git', 'decision'].includes(e.kind))
                    return (
                      <p className={'event ' + e.kind} key={e.id}>
                        {d.message ||
                          d.output ||
                          (e.kind === 'stopped'
                            ? t('Stopped', '已停止')
                            : d.allow
                              ? t('Approved', '已批准')
                              : t('Denied', '已拒绝'))}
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
                    {job.status === 'approval'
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
            tick: events.filter((e) => e.kind === 'tool' || e.kind === 'git').length,
            review,
            busy,
            notify,
          }}
          close={() => panel(false)}
        />
      )}
      {revision && <Review revision={revision} close={() => review(null)} />}
      {show && (
        <Modal title={t('Working directory', '工作目录')} close={() => setShow(false)}>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              const data = Object.fromEntries(new FormData(e.target))
              const remote = db.executors.find((x) => x.id === data.executor)
              if (!s)
                setPrefs({ ...prefs, ...data, mode: remote && !remote.write ? 'read' : prefs.mode })
              setShow(false)
            }}
          >
            <label>
              {t('Executor', '执行器')}
              <select name="executor" disabled={!!s} defaultValue={opts.executor}>
                <option value="local">{t('Local', '本地')}</option>
                {db.executors.map((e) => (
                  <option key={e.id} value={e.id}>
                    {e.name} · {e.addr}
                  </option>
                ))}
              </select>
            </label>
            <label>
              {t('Project path', '项目路径')}
              <input required name="cwd" readOnly={!!s} defaultValue={opts.cwd} />
            </label>
            <div className="note">
              {s
                ? t(
                    'The executor and directory are fixed for this session. Start a new one to switch.',
                    '此会话的执行器和目录已固定。请新建会话以切换。',
                  )
                : t(
                    'Enter a directory under the selected executor root. Add remote executors in Settings.',
                    '输入所选执行器根目录下的路径。可在设置中添加远程执行器。',
                  )}
              <br />
              {t('Local root', '本地根目录')} · {db.root}
            </div>
            <button className="primary full">
              {s ? t('Done', '完成') : t('Use workspace', '使用工作区')}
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
          <ModeInfo mode={opts.mode} />
          <div className="row">
            {s && (
              <button
                className="danger"
                disabled={busy}
                onClick={async () => {
                  if (confirm(t('Delete this session and its history?', '确认删除会话和历史？'))) {
                    await call('', null, 'DELETE')
                    create()
                    refresh()
                  }
                }}
              >
                <Trash2 />
                {t('Delete', '删除')}
              </button>
            )}
            <button
              className="primary"
              disabled={busy}
              onClick={async () => {
                await change({ title: edit.title, system: edit.system })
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
function Tool({ d, result, approval, decision, review, busy }) {
  const t = useT(),
    { name, args } = d.call
  const I =
    {
      read_file: FileText,
      write_file: FilePenLine,
      edit_file: FilePenLine,
      search: Search,
      run: Terminal,
      git: GitBranch,
      list_files: FolderOpen,
    }[name] || Box
  return (
    <div className={'tool ' + (approval ? 'pending' : '')}>
      <details open={approval || undefined}>
        <summary>
          <I />
          <b>{name}</b>
          <span>{args.command || args.query || args.path || args.action || '.'}</span>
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
        <pre>
          {Object.entries(args)
            .map(([k, v]) => k + '  ' + v)
            .join('\n\n')}
        </pre>
        {result && (
          <div className="tooloutput">
            <div className="row">
              <strong>{t('Result', '返回结果')}</strong>
              <CopyButton text={result.output} />
            </div>
            {name === 'read_file' && args.path?.endsWith('.md') && !result.error ? (
              <Markdown text={result.output} />
            ) : name === 'git' && args.action === 'diff' ? (
              <Diff diff={result.output} />
            ) : (
              <pre className={name === 'run' ? 'terminal' : ''}>{result.output}</pre>
            )}
          </div>
        )}
      </details>
      {approval && (
        <div className="permission">
          <strong>
            <ShieldCheck />
            {t('Allow this action?', '允许此次操作？')}
          </strong>
          {name === 'run' && (
            <p>
              {t(
                'This command runs with your OS privileges, outside file tool restrictions.',
                '此命令以您的系统账户权限执行，不受文件工具限制。',
              )}
            </p>
          )}
          <div className="inline">
            <button className="secondary" onClick={() => decision(false)}>
              {t('Deny', '拒绝')}
            </button>
            <button className="primary" onClick={() => decision(true)}>
              {t('Allow', '允许')}
            </button>
          </div>
        </div>
      )}
      {result?.diff && (
        <button className="revision" onClick={() => review(result)}>
          <FileCode2 />
          <span>{result.path || t('View revision', '查看更改')}</span>
          <Changes diff={result.diff} />
          <ChevronRight />
        </button>
      )}
    </div>
  )
}
function MinusIcon() {
  return <X />
}
createRoot(document.getElementById('root')).render(<App />)
