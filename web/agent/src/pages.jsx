import React, { useState, useEffect } from 'react'
import {
  Activity,
  Cpu,
  MemoryStick,
  Database,
  ArrowDownLeft,
  ArrowUpRight,
  Layers,
  ChevronDown,
  HardDrive,
  Server,
  Unplug,
  Plus,
  RefreshCw,
  Search,
  Monitor,
  Sun,
  Moon,
  Globe,
  Trash2,
  Copy,
  Shield,
  Network,
  Check,
  Terminal,
  Clock3,
  Radio,
  Pause,
  Play,
} from 'lucide-react'
import {
  api,
  usePoll,
  useT,
  IconButton,
  CopyButton,
  Modal,
  num,
  short,
  size,
  pct,
  timestamp,
} from './lib'
import { Bar, KV } from './inspector'

function Traffic({ data, range }) {
  const t = useT(),
    [hover, set] = useState(null)
  const max = Math.max(...data.map((d) => d.input + d.output), 1),
    step = 720 / data.length
  const label = (d) =>
    new Date(d.ts).toLocaleString([], {
      timeZone: 'UTC',
      ...(range === 'day'
        ? { hour: '2-digit', minute: '2-digit', hour12: false }
        : range === 'months'
          ? { month: 'short', year: '2-digit' }
          : { month: 'short', day: 'numeric' }),
    })
  const active = data[hover]
  return (
    <div className="card traffic">
      <div className="row">
        <h3>{t('Token volume', '词元用量')}</h3>
        <div className="inline muted small">
          {[t('Uncached input', '未缓存输入'), t('Cached', '缓存'), t('Output', '输出')].map((s, i) => (
            <span key={s}>
              <i style={{ background: ['var(--accent)', 'var(--secret)', 'var(--amber)'][i] }} />
              {s}
            </span>
          ))}
        </div>
      </div>
      <div className="plot">
        <svg
          viewBox="0 0 780 202"
          role="img"
          aria-label={t('Token history', '词元使用历史')}
          onMouseLeave={() => set(null)}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((f) => (
            <g key={f}>
              <text x="0" y={175 - f * 155}>
                {short(Math.round(f * max))}
              </text>
              <path stroke="var(--border)" strokeDasharray="3 4" d={'M45 ' + (171 - f * 155) + 'h723'} />
            </g>
          ))}
          {data.map((d, i) => {
            const x = 46 + i * step
            const h = (v) => (v / max) * 155
            return (
              <g key={d.ts} transform={'translate(' + x + ' 0)'} onMouseEnter={() => set(i)}>
                <rect
                  width={step}
                  y="0"
                  height="177"
                  fill={i === hover ? 'var(--hover)' : 'transparent'}
                />
                {[
                  [d.input - d.cached, 0, 'var(--accent)'],
                  [d.cached, d.input - d.cached, 'var(--secret)'],
                  [d.output, d.input, 'var(--amber)'],
                ].map(([v, bg, c]) => (
                  <rect
                    key={c}
                    rx="3"
                    x={step * 0.17}
                    width={step * 0.66}
                    y={171 - h(v + bg)}
                    height={h(v)}
                    fill={c}
                    pointerEvents="none"
                  />
                ))}
                {i % Math.ceil(data.length / 8) === 0 && (
                  <text x={step / 2} y="195" textAnchor="middle">
                    {label(d)}
                  </text>
                )}
              </g>
            )
          })}
        </svg>
        {active && (
          <div className="tip" style={{ left: Math.min(74, (hover * 90) / data.length + 5) + '%' }}>
            <b>{label(active)} UTC</b>
            <br />
            {num(active.input)} {t('input', '输入')} · {num(active.cached)} {t('cached', '缓存')}
            <br />
            {num(active.output)} {t('output', '输出')}
          </div>
        )}
      </div>
    </div>
  )
}
export function Stats({ db, stats, range, setRange }) {
  const t = useT(),
    s = stats.series || [],
    live = stats.live || {},
    hw = stats.hardware || {}
  const sum = (k) => s.reduce((n, d) => n + d[k], 0)
  const rate = (n, d) => (d ? ((n * 1000) / d).toFixed(1) : '—')
  const active = live.active || [],
    decoding = active.filter((a) => a.rate != null)
  const modes = {
    day: t('24 hours', '24 小时'),
    week: t('7 days', '7 天'),
    month: t('30 days', '30 天'),
    weeks: t('12 weeks', '12 周'),
    months: t('12 months', '12 个月'),
  }
  const [gpu, chooseGpu] = useState(false)
  const processes = gpu ? hw.jobs : hw.processes
  const metrics = [
    [
      Activity,
      t('Active requests', '活跃请求'),
      active.length,
      num(sum('requests')) + ' ' + t('completed', '已完成'),
    ],
    [
      ArrowDownLeft,
      t('Prefill', '预填充'),
      rate(sum('input') - sum('cached'), sum('prefill')),
      t('uncached tok/s · per request', '未缓存词元/秒 · 每请求'),
    ],
    [
      ArrowUpRight,
      t('Decode', '解码'),
      rate(sum('decoded'), sum('decode')),
      t('tok/s · per request', '词元/秒 · 每请求'),
    ],
    [
      Layers,
      t('Cache hit rate', '缓存命中率'),
      pct(sum('cached'), sum('input')),
      short(sum('cached')) + ' ' + t('cached tokens', '已缓存词元'),
    ],
  ]
  return (
    <main className="page">
      <div className="wrap">
        <div className="row heading">
          <div>
            <div className="eyebrow">
              <i className="live" />
              {t('Inference server', '推理服务')}
            </div>
            <h1>{t('Overview', '概览')}</h1>
            <div className="muted">
              {db.model} · {size(stats.weights)} {t('weights', '模型权重')}
            </div>
          </div>
          <div className="segments">
            {Object.entries(modes).map(([m, name]) => (
              <button key={m} className={m === range ? 'on' : ''} onClick={() => setRange(m)}>
                {name}
              </button>
            ))}
          </div>
        </div>
        <div className="metrics">
          {metrics.map(([I, k, n, d]) => (
            <div className="card" key={k}>
              <div className="muted inline">
                <I />
                {k}
              </div>
              <h2>{n}</h2>
              <div className="muted small">{d}</div>
            </div>
          ))}
        </div>
        <div className="card totals">
          {[
            [t('Input', '输入'), 'input'],
            [t('Output', '输出'), 'output'],
            [t('Cached input', '缓存输入'), 'cached'],
          ].map(([l, k]) => (
            <span key={k}>
              {l}
              <b>{num(sum(k))}</b>
            </span>
          ))}
        </div>
        {!!s.length && <Traffic data={s} range={range} />}
        <div className="two">
          <div className="card">
            <KV live={live} />
            <div className="row small">
              <span>{t('Capacity', '总量')}</span>
              <b>{num(live.kv_total)}</b>
            </div>
          </div>
          <div className="card">
            <h3>
              <Activity />
              {t('Live requests', '实时请求')} <small>{active.length}</small>
            </h3>
            <div className="requestlist">
              {active.length ? (
                active.map((a) => (
                  <div className="row small" key={a.id}>
                    <span>#{a.id}</span>
                    <span>{num(a.tokens)} tokens</span>
                    <b>
                      {a.rate == null
                        ? t('Prefill / queued', '预填充 / 等待')
                        : a.rate.toFixed(1) + ' tok/s'}
                    </b>
                  </div>
                ))
              ) : (
                <span className="muted">{t('No active requests', '暂无活跃请求')}</span>
              )}
            </div>
          </div>
        </div>
        <div className="card">
          <h3>
            <Cpu />
            {t('Hardware', '硬件')}
          </h3>
          <div className="hw">
            <b>CPU</b>
            <Bar items={[[hw.cpu, 'var(--accent)']]} />
            <span>{hw.cpu?.toFixed(1)}%</span>
            <span>
              RAM · {size(hw.ram)} / {size(hw.total)}
            </span>
          </div>
          {hw.gpus?.map(([id, n, u, used, total, temp]) => (
            <div key={id} className="hw">
              <b>
                #{id} {n}
              </b>
              <Bar items={[[+u, 'var(--secret)']]} />
              <span>
                {u}% · {temp}°C
              </span>
              <span>
                VRAM · {size(used * 1048576)} / {size(total * 1048576)}
              </span>
            </div>
          ))}
          {!hw.gpus?.length && (
            <p className="muted">{t('GPU telemetry unavailable', '无法获取 GPU 信息')}</p>
          )}
        </div>
        <div className="card">
          <div className="row">
            <h3>{t('Top 10 processes', '前 10 个进程')}</h3>
            <div className="segments">
              {['CPU', 'GPU'].map((k, i) => (
                <button className={!!i === gpu ? 'on' : ''} key={k} onClick={() => chooseGpu(!!i)}>
                  {k}
                </button>
              ))}
            </div>
          </div>
          <table>
            <thead>
              <tr>
                <th>PID</th>
                <th>{t('Process', '进程')}</th>
                {!gpu && <th>CPU</th>}
                <th>{gpu ? 'VRAM' : 'RAM'}</th>
              </tr>
            </thead>
            <tbody>
              {processes?.map(([id, name, v, m], i) => (
                <tr key={i}>
                  <td>{id}</td>
                  <td>{name}</td>
                  {!gpu && <td>{v.toFixed(1)}%</td>}
                  <td>{gpu ? size(v * 1048576) : size(m)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!processes?.length && (
            <p className="muted">{t('No processes reported by this host', '此主机未报告进程')}</p>
          )}
        </div>
        <p className="muted small">
          {t(
            'UTC buckets · Prefill includes queue time. Decode excludes the first token. Rates are weighted by request duration.',
            '按 UTC 分组 · 预填充含排队时间。解码不含首个词元。速率按请求时长加权。',
          )}{' '}
          {stats.dropped > 0 && t('Dropped records', '丢失的记录') + ' ' + stats.dropped}
        </p>
      </div>
    </main>
  )
}
export function Logs() {
  const t = useT(),
    [search, setSearch] = useState(''),
    [kind, setKind] = useState(''),
    [rows, setRows] = useState([]),
    [paused, pause] = useState(false)
  const load = async (before = 0) => api('logs?' + new URLSearchParams({ search, kind, before }))
  usePoll(
    async (stale) => {
      const data = await load()
      if (!stale()) setRows(data)
    },
    paused ? 0 : 3000,
    [search, kind],
  )
  return (
    <main className="page">
      <div className="wrap">
        <div className="row heading">
          <h1>{t('Activity log', '活动日志')}</h1>
          <button className="secondary" onClick={() => pause(!paused)}>
            {paused ? <Play /> : <Pause />}
            {paused ? t('Resume', '继续') : t('Pause', '暂停')}
          </button>
        </div>
        <div className="row inputrow">
          <input
            value={search}
            placeholder={t('Search requests, events, or sequence IDs', '搜索请求、事件或序列号')}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="">{t('All events', '全部事件')}</option>
            {['api', 'inference', 'tool', 'git', 'executor', 'system', 'error'].map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </div>
        <div className="card logs">
          {rows.map((r) => (
            <div key={r.id}>
              <time title={new Date(r.ts).toLocaleString()}>{timestamp(r.ts)}</time>
              <b className={r.kind}>{r.kind}</b>
              <code>{r.message}</code>
            </div>
          ))}
          {!rows.length && <p>{t('No matching activity', '没有匹配的活动')}</p>}
        </div>
        {rows.length >= 150 && (
          <button
            className="secondary"
            onClick={async () => {
              if (!paused) {
                pause(true)
              }
              const data = await load(rows.at(-1).id)
              setRows([...rows, ...data])
            }}
          >
            {t('Older events', '更早的事件')}
          </button>
        )}
      </div>
    </main>
  )
}
export function Settings({ db, refresh, notify, theme, setTheme, lang, setLang }) {
  const t = useT(),
    [add, setAdd] = useState(false),
    [addr, setAddr] = useState('127.0.0.1:9443'),
    [write, setWrite] = useState(false),
    [secret, setSecret] = useState(''),
    [busy, setBusy] = useState(false)
  const share = db.sharing
  async function send(path, body, method) {
    setBusy(true)
    try {
      const r = await api(path, body, method)
      setSecret(r.token || '')
      setAdd(false)
      await refresh()
    } catch (e) {
      notify(e.message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <main className="page">
      <div className="wrap settings">
        <h1>{t('Settings', '设置')}</h1>
        <h3>{t('Appearance', '外观')}</h3>
        <div className="card">
          <div className="row">
            <strong>
              <Sun />
              {t('Theme', '主题')}
            </strong>
            <div className="segments">
              {[
                [Monitor, 'system', t('System', '系统')],
                [Sun, 'light', t('Light', '浅色')],
                [Moon, 'dark', t('Dark', '深色')],
              ].map(([I, v, n]) => (
                <button key={v} className={theme === v ? 'on' : ''} onClick={() => setTheme(v)}>
                  <I />
                  {n}
                </button>
              ))}
            </div>
          </div>
          <div className="row">
            <strong>
              <Globe />
              {t('Language', '语言')}
            </strong>
            <select value={lang} onChange={(e) => setLang(e.target.value)}>
              <option value="en">English</option>
              <option value="zh">简体中文</option>
            </select>
          </div>
        </div>
        <div className="row">
          <h3>{t('Executors', '执行器')}</h3>
          <button className="secondary" onClick={() => setAdd(true)}>
            <Plus />
            {t('Add executor', '添加执行器')}
          </button>
        </div>
        <div className="card">
          <div className="row">
            <strong>
              <Monitor />
              {t('Local', '本地')}
            </strong>
            <code>{db.root}</code>
          </div>
          {db.executors.map((e) => (
            <div key={e.id} className="row">
              <strong>
                <Server />
                {e.name}
              </strong>
              <code>
                {e.addr} · {e.write ? t('Read & write', '读写') : t('Read only', '只读')}
              </code>
              <IconButton
                title={t('Remove', '移除')}
                onClick={() =>
                  confirm(t('Disconnect this executor?', '断开此执行器？')) &&
                  send('executors/' + e.id, null, 'DELETE')
                }
              >
                <Unplug />
              </IconButton>
            </div>
          ))}
          <p className="small muted">
            {t(
              'Remote executors support files, search and Git. Shell commands are local only.',
              '远程执行器支持文件、搜索和 Git。命令仅在本地执行。',
            )}
          </p>
        </div>
        <h3>{t('Share this executor', '共享此执行器')}</h3>
        <div className="card">
          <div className="row">
            <strong>
              <Network />
              {share ? share.addr : t('Sharing off', '未共享')}
            </strong>
            {share && (
              <button className="danger" onClick={() => send('share', { enabled: false })}>
                {t('Stop sharing', '停止共享')}
              </button>
            )}
          </div>
          <p className="muted">
            {t(
              'The pairing token grants access to all files under',
              '配对令牌授予以下目录内所有文件的访问权限',
            )}{' '}
            <code>{db.root}</code>.{' '}
            {t(
              'Only share a trusted, isolated workspace. Sharing ends on restart.',
              '请仅共享可信的独立工作区。重启后共享自动停止。',
            )}
          </p>
          {!share ? (
            <>
              <label>
                {t('Bind IP and port', '监听 IP 和端口')}
                <input value={addr} onChange={(e) => setAddr(e.target.value)} />
              </label>
              <label className="inline">
                <input type="checkbox" checked={write} onChange={(e) => setWrite(e.target.checked)} />
                {t('Allow file and Git changes', '允许修改文件和 Git')}
              </label>
              <button
                className="primary"
                disabled={busy}
                onClick={() =>
                  confirm(t('Enable TLS sharing for this workspace?', '确认启用 TLS 共享？')) &&
                  send('share', { enabled: true, addr, write })
                }
              >
                <Shield />
                {t('Enable sharing', '启用共享')}
              </button>
            </>
          ) : (
            <>
              <b>{share.write ? t('Read & write', '读写') : t('Read only', '只读')}</b>
              {secret ? (
                <>
                  <div className="row">
                    <span>
                      {t(
                        'Copy the pairing token now. It is shown once.',
                        '请立即复制配对令牌，仅显示一次。',
                      )}
                    </span>
                    <CopyButton text={secret} />
                  </div>
                  <textarea readOnly value={secret} onFocus={(e) => e.target.select()} />
                </>
              ) : (
                <p>{t('Stop and restart sharing to rotate the token.', '停止并重新共享以更换令牌。')}</p>
              )}
            </>
          )}
        </div>
        {add && (
          <Modal title={t('Pair remote executor', '配对远程执行器')} close={() => setAdd(false)}>
            <form
              onSubmit={(e) => {
                e.preventDefault()
                send('executors', Object.fromEntries(new FormData(e.target)))
              }}
            >
              <label>
                {t('Name', '名称')}
                <input name="name" autoFocus required placeholder="Build server" />
              </label>
              <label>
                {t('IP and port', 'IP 和端口')}
                <input name="addr" placeholder="192.168.1.20:9443" required />
              </label>
              <label>
                {t('Pairing token', '配对令牌')}
                <input name="token" type="password" autoComplete="off" required />
              </label>
              <button disabled={busy} className="primary">
                {t('Verify and connect', '验证并连接')}
              </button>
            </form>
          </Modal>
        )}
      </div>
    </main>
  )
}
