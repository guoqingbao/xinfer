import React, { useState, useRef } from 'react'
import {
  Activity,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  Clock3,
  Cpu,
  Database,
  GitBranch,
  Globe,
  ListFilter,
  Pause,
  Play,
  Plug,
  Search,
  Server,
  Terminal,
  X,
} from 'lucide-react'
import { api, usePoll, useT, CopyButton, num } from './lib'
import { parseEvent, histogram, cacheRate } from './activity.mjs'
import './activity.css'

const kinds = {
  api: [Globe, 'API', 'API'],
  inference: [Cpu, 'Inference', '推理'],
  ngram: [Database, 'N-gram', 'N-gram'],
  tool: [Terminal, 'Tool', '工具'],
  git: [GitBranch, 'Git', 'Git'],
  executor: [Plug, 'Executor', '执行器'],
  system: [Server, 'System', '系统'],
  error: [CircleAlert, 'Error', '错误'],
}
const clock = new Intl.DateTimeFormat('en-GB', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})
const stamp = (ts) =>
  new Date(ts).toLocaleString(document.documentElement.lang, {
    dateStyle: 'medium',
    timeStyle: 'medium',
    hour12: false,
  })
const when = (ms) => (ms < 1000 ? ms + ' ms' : (ms / 1000).toFixed(2) + ' s')

function Volume({ rows }) {
  const t = useT()
  const [hover, set] = useState(null)
  const { start, end, width, bins, max } = React.useMemo(() => histogram(rows), [rows])
  const totals = {}
  for (const row of rows) totals[row.kind] = (totals[row.kind] || 0) + 1
  const active = hover === null || !bins[hover]?.total ? null : bins[hover]
  const sameDay = new Date(start).toDateString() === new Date(end).toDateString()
  return (
    <div className="card volume">
      <div className="volumeHeading">
        <div className="inline">
          <Activity />
          <strong>{t('Event volume', '事件分布')}</strong>
          <span>
            {num(rows.length)} {t('shown', '条记录')}
          </span>
        </div>
        <div className="logLegend">
          {Object.entries(kinds).map(([kind, [, en, zh]]) =>
            totals[kind] ? (
              <span key={kind} data-kind={kind}>
                <i />
                {t(en, zh)} <b>{num(totals[kind])}</b>
              </span>
            ) : null,
          )}
        </div>
      </div>
      <div className="logPlot" onMouseLeave={() => set(null)}>
        {bins.map((bin, i) => (
          <div className="logBar" key={i} onMouseEnter={() => set(i)}>
            <div style={{ height: (bin.total / max) * 100 + '%' }}>
              {Object.keys(kinds).map((k) =>
                bin.kinds[k] ? <i key={k} data-kind={k} style={{ flex: bin.kinds[k] }} /> : null,
              )}
            </div>
          </div>
        ))}
        {active && (
          <div
            className="logTip"
            style={{
              left: ((hover + 0.5) / bins.length) * 100 + '%',
              transform: hover < 15 ? 'none' : hover > 44 ? 'translateX(-100%)' : 'translateX(-50%)',
            }}
          >
            <b>
              {clock.format(start + width * hover)} –{' '}
              {clock.format(Math.min(end, start + width * (hover + 1)))}
            </b>
            <div>
              {active.total} {t('events', '条事件')}
            </div>
          </div>
        )}
      </div>
      <div className="row logAxis">
        <span>{stamp(start)}</span>
        <span>{sameDay ? clock.format(end) : stamp(end)}</span>
      </div>
    </div>
  )
}

function Entry({ row, sessions }) {
  const t = useT()
  const [Icon, en, zh] = kinds[row.kind] || [Activity, row.kind, row.kind]
  const e = parseEvent(row)
  let title = row.message,
    info,
    timing
  if (e.method) {
    title = (
      <>
        <b>{e.method}</b> {e.path}
      </>
    )
    info = <span className="httpStatus">{e.status}</span>
    timing = (
      <>
        {t('Headers', '响应头')} <b>{when(e.headers)}</b>
      </>
    )
  } else if (e.ngram) {
    const n = e.ngram
    title = <><b>#{n.seq}</b> · {n.prefill ? t('Prefill', '预填充') : t('Decode', '解码')} · {num(n.misses)} {t('row misses','行未命中')}</>
    info = <>{cacheRate(n)} {t('hit','命中')} <i /> {num(n.evictions)} {t('evictions','行被淘汰')}</>
    timing = <>{t('Wait', '等待')} <b>{when(n.wait_ms)}</b></>
  } else if (e.sequence) {
    title = (
      <>
        {t('Sequence', '序列')} <b>#{e.sequence}</b>
      </>
    )
    info = (
      <>
        {num(e.input)} {t('in', '输入')} <i /> {num(e.cached)} {t('cached', '缓存')} <i />{' '}
        {num(e.output)} {t('out', '输出')}
      </>
    )
    timing = (
      <>
        {t('First token', '首词元')} <b>{when(e.first)}</b> <i /> <b>{e.rate} tok/s</b>
      </>
    )
  } else if (e.session) {
    title = <b>{e.name}</b>
    info = sessions.get(e.session) || e.session.slice(0, 8)
    if (e.duration) timing = <b>{when(e.duration)}</b>
  }
  return (
    <details className="logEntry" data-kind={row.kind}>
      <summary>
        <time title={stamp(row.ts)}>{clock.format(row.ts)}</time>
        <span className="logKind">
          <Icon />
          {t(en, zh)}
        </span>
        <span className="logMessage">
          <span>{title}</span>
          {info && <small>{info}</small>}
        </span>
        <span className="logTiming">{timing}</span>
        <ChevronRight />
      </summary>
      <div className="logDetail">
        <div className="row">
          <span>
            #{row.id} · {stamp(row.ts)}
          </span>
          <CopyButton text={row.message} />
        </div>
        {e.ngram && (
          <div className="logRates">
            <b>{t('Row hits', '命中行数')}</b>
            <span>GPU {num(e.ngram.gpu_hits)}</span>
            <span>CPU {num(e.ngram.hits)}</span>
            <span>{t('CPU rows in use','CPU 已用行数')} {num(e.ngram.used)} / {num(e.ngram.capacity)}</span>
          </div>
        )}
        {e.sequence && (
          <div className="logRates">
            <b>{e.model}</b>
            <span>
              {t('Prefill', '预填充')} {e.prefill} tok/s
            </span>
            <span>
              {t('Decode', '解码')} {e.rate} tok/s · {when(e.decode)}
            </span>
          </div>
        )}
        <code>{row.message}</code>
      </div>
    </details>
  )
}

export function Logs({ db }) {
  const t = useT()
  const [search, setSearch] = useState('')
  const [kind, setKind] = useState('')
  const [paused, pause] = useState(false)
  const [older, loading] = useState(false)
  const [error, fail] = useState(false)
  const [page, show] = useState({ rows: [] })
  const query = new URLSearchParams({ search: search.trim(), kind }).toString()
  const version = useRef(0)
  const load = (before) => api('logs?' + query + '&before=' + before)
  usePoll(
    async (stale) => {
      if (paused && page.query === query) return
      const current = ++version.current
      try {
        const rows = await load(0)
        if (!stale() && current === version.current) {
          show({ rows, query, more: rows.length === 150 })
          fail(false)
        }
      } catch {
        if (!stale() && current === version.current) fail(true)
      }
    },
    paused ? 0 : 3000,
    [query],
  )
  async function more() {
    const current = ++version.current
    pause(true)
    loading(true)
    try {
      const rows = await load(page.rows.at(-1).id)
      if (current === version.current) {
        show({ rows: [...page.rows, ...rows], query, more: rows.length === 150 })
        fail(false)
      }
    } catch {
      if (current === version.current) fail(true)
    } finally {
      loading(false)
    }
  }
  const sessions = new Map(db.sessions.map((s) => [s.id, s.title]))
  const rows = page.query === query ? page.rows : []
  return (
    <main className="page activityPage">
      <div className="wrap">
        <div className="row logHeading">
          <div>
            <h1>{t('Activity log', '活动日志')}</h1>
            <div className="logState">
              <span className={error ? 'lost' : paused ? 'paused' : ''}>
                <i />
                {error ? t('Offline', '离线') : paused ? t('Paused', '已暂停') : t('Live', '实时')}
              </span>
              {paused ? t('Updates paused', '已暂停更新') : t('Updates every 3 seconds', '每 3 秒更新')}
            </div>
          </div>
          <button className="secondary" disabled={older} onClick={() => pause(!paused)}>
            {paused ? <Play /> : <Pause />}
            {paused ? t('Resume', '继续') : t('Pause', '暂停')}
          </button>
        </div>
        {rows.length > 0 && <Volume rows={rows} />}
        <div className="card logs">
          <div className="logControls">
            <div className="logSearch">
              <Search />
              <input
                aria-label={t('Search activity', '搜索活动')}
                value={search}
                placeholder={t('Search activity…', '搜索活动…')}
                onChange={(e) => setSearch(e.target.value)}
              />
              {search && (
                <button aria-label={t('Clear search', '清空搜索')} onClick={() => setSearch('')}>
                  <X />
                </button>
              )}
            </div>
            <div className="kindPicker">
              <ListFilter />
              <select
                aria-label={t('Event type', '事件类型')}
                value={kind}
                onChange={(e) => setKind(e.target.value)}
              >
                <option value="">{t('All events', '全部事件')}</option>
                {Object.entries(kinds).map(([k, [, en, zh]]) => (
                  <option key={k} value={k}>
                    {t(en, zh)}
                  </option>
                ))}
              </select>
              <ChevronDown />
            </div>
          </div>
          {error && (
            <div className="logError" role="alert">
              {t('Could not refresh the log.', '日志刷新失败。')}
            </div>
          )}
          {rows.length ? (
            <>
              <div className="logColumns">
                <span>
                  <Clock3 />
                  {t('Time', '时间')}
                </span>
                <span>{t('Type', '类型')}</span>
                <span>{t('Event', '事件')}</span>
                <span>{t('Timing', '耗时')}</span>
              </div>
              {rows.map((row) => (
                <Entry key={row.id} row={row} sessions={sessions} />
              ))}
              {page.more && (
                <div className="logMore">
                  <button className="secondary" disabled={older} onClick={more}>
                    <ChevronDown />
                    {older ? t('Loading…', '加载中…') : t('Older events', '更早的事件')}
                  </button>
                </div>
              )}
            </>
          ) : (
            !error && (
              <div className="logEmpty">
                <Search />
                <b>
                  {page.query === query
                    ? t('No matching activity', '没有匹配的活动')
                    : t('Loading…', '加载中…')}
                </b>
                {(search || kind) && (
                  <button
                    className="secondary"
                    onClick={() => {
                      setSearch('')
                      setKind('')
                    }}
                  >
                    {t('Clear filters', '清空筛选')}
                  </button>
                )}
              </div>
            )
          )}
        </div>
      </div>
    </main>
  )
}
