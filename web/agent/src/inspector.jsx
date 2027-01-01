import React, { useState, useEffect } from 'react'
import {
  GitBranch,
  GitPullRequest,
  ArrowRight,
  ChevronDown,
  ChevronRight,
  Check,
  Plus,
  Minus,
  FileCode2,
  HardDrive,
  History,
  X,
  RefreshCw,
  Layers,
  FolderOpen,
  Database,
  GitCommitHorizontal,
  LoaderCircle,
  Server,
} from 'lucide-react'
import { api, useT, IconButton, CopyButton, Modal, Changes, RevisionKind, Diff, short, num, pct, base } from './lib'

export function Bar({ items, className = '' }) {
  return (
    <div className={'bar ' + className}>
      {items.map(([width, color, label], i) => (
        <span
          key={i}
          title={label}
          style={{ width: Math.min(100, width || 0) + '%', background: color }}
        />
      ))}
    </div>
  )
}
export function KV({ live = {} }) {
  const t = useT(),
    total = live.kv_total || 1,
    used = live.kv_used || 0,
    cached = live.prefix || 0
  return (
    <div className="kv">
      <div className="row">
        <strong>
          <Database />
          {t('Global KV cache', '全局 KV 缓存')}
        </strong>
        <b>{pct(used, total)}</b>
      </div>
      <Bar
        items={[
          [(cached / total) * 100, 'var(--secret)'],
          [((used - cached) / total) * 100, 'var(--accent)'],
        ]}
      />
      <div className="row small">
        <span>
          {short(used)} {t('used', '已用')}
        </span>
        <span>
          {short(live.kv_free)} {t('free', '可用')}
        </span>
      </div>
      <div className="muted tiny">
        {t('Shared across all API sessions', '所有 API 会话共享')} · {short(cached)}{' '}
        {t('prefix', '前缀')}
      </div>
    </div>
  )
}

function Context({ context, promptUsage, limit, threshold = 80, compacting }) {
  const t = useT(),
    u = context?.usage || {},
    used = u.total_tokens || 0,
    parts = context?.parts || {},
    { input, cached } = promptUsage ?? { input: 0, cached: 0 }
  const data = [
    [t('System prompt', '系统提示'), parts.system, '#8165da'],
    [t('Tool definitions', '工具定义'), parts.definitions, '#9aa4fc'],
    [t('User messages', '用户输入'), parts.user, '#21b298'],
    [t('Tool responses', '工具返回'), parts.tool, '#d79253'],
    [t('Tool calls', '工具调用'), parts.calls, '#6198dd'],
    [t('Model text', '模型文本'), parts.assistant, '#d477ac'],
    [
      context?.live ? t('Current generation', '当前输出') : t('Latest generation', '最近输出'),
      u.completion_tokens,
      '#508577',
    ],
  ]
  // Model templates render function arguments differently from serialized JSON.
  const sum = data.reduce((a, b) => a + (b[1] || 0), 0)
  if (sum > used) {
    let allocated = 0,
      raw = 0
    for (const item of data.slice(0, -1)) {
      raw += item[1] || 0
      const target = Math.round((raw * (u.prompt_tokens || 0)) / (sum - (u.completion_tokens || 0)))
      item[1] = target - allocated
      allocated = target
    }
  }
  data.push([t('Template & other', '模板及其他'), Math.max(used - sum, 0), '#9fa5ae'])
  return (
    <section>
      <h4>
        <Layers />
        {t('Session context', '会话上下文')}
      </h4>
      <div className="row">
        <b className="value inline">
          <i className="meter" style={{ '--fill': pct(Math.min(used, limit), limit) }} />
          {pct(used, limit)}
        </b>
        <span className="muted">
          {num(used)} / {short(limit)}
        </span>
      </div>
      <div className="contextTrack" style={{ '--threshold': threshold + '%' }}>
        <Bar
          className="contextbar"
          items={data.map(([l, v, c]) => [(100 * v) / limit, c, l])}
        />
      </div>
      <div className="row small compactHint">
        <span>
          {compacting
            ? t('Compacting context…', '正在压缩上下文…')
            : used * 100 >= threshold * limit
              ? t('Compaction threshold reached', '已达到压缩阈值')
              : t('Auto-compact at', '自动压缩阈值')}
        </span>
        <b>{threshold}%</b>
      </div>
      {compacting || context?.compacted ? (
        <div className="tiny muted">
          {compacting
            ? t('Prompt before compaction', '压缩前的输入')
            : t('Prompt after compaction', '压缩后的输入')}
        </div>
      ) : (
        <>
          <div className="legend">
            {data.map(([l, v, c]) => (
              <div key={l} className="row">
                <span>
                  <i style={{ background: c }} />
                  {l}
                </span>
                <span>{num(v)}</span>
              </div>
            ))}
          </div>
          <div className="tiny muted">
            {context?.live
              ? t('Current inference · tokenizer estimates by category', '当前推理 · 各分类由分词器估算')
              : t('Last inference · tokenizer estimates by category', '上次推理 · 各分类由分词器估算')}
            {context?.trimmed ? ' · ' + t('Older turns trimmed', '已裁剪早期对话') : ''}
          </div>
        </>
      )}
      <div className="row hit">
        <span>{t('Session prompt cache hit rate', '会话提示缓存命中率')}</span>
        <b>{input ? pct(cached, input) : '—'}</b>
      </div>
      <div className="muted small">
        {num(cached)} / {num(input)} {t('input tokens cached', '输入词元已命中缓存')}
      </div>
    </section>
  )
}
export function Review({ revision, close }) {
  const t = useT()
  return (
    <Modal title={t('Code review', '代码审查')} close={close} wide>
      <div className="row diffhead">
        <FileCode2 />
        <strong>{revision.path || t('Working tree', '工作区')}</strong>
        <RevisionKind kind={revision.kind} />
        {revision.diff && <Changes diff={revision.diff} />}
        {revision.diff && <CopyButton text={revision.diff} />}
      </div>
      {revision.observed && (
        <p className="muted small">{t(
          'This change appeared during the command. Another editor or process may have made it.',
          '此更改出现在命令执行期间，也可能来自其他编辑器或进程。',
        )}</p>
      )}
      {revision.kind && !revision.diff ? (
        <p className="muted">{t('No text preview available', '无可用文本预览')}</p>
      ) : (
        <Diff diff={revision.diff} />
      )}
    </Modal>
  )
}
export function Inspector({
  session,
  context,
  promptUsage,
  compacting,
  ready,
  stats,
  db,
  refresh,
  tick,
  review,
  close,
  busy,
  notify,
}) {
  const t = useT(),
    [repo, setRepo] = useState(),
    [error, setError] = useState(''),
    [nonce, reload] = useState(0),
    [dialog, show] = useState(''),
    [field, setField] = useState(''),
    [log, setLog] = useState(''),
    [working, setWorking] = useState(false)
  const git = (body) => api('sessions/' + session.id + '/git', body)
  useEffect(() => {
    let cancel = false
    git({ action: 'status' })
      .then((r) => {
        if (!cancel) {
          setRepo(r.repo)
          setError('')
        }
      })
      .catch((e) => {
        if (!cancel) setError(e.message)
      })
    return () => {
      cancel = true
    }
  }, [session.id, nonce, tick])
  const disabled =
    working ||
    busy ||
    session.mode === 'read' ||
    (session.executor !== 'local' && !db.executors.find((e) => e.id === session.executor)?.write)
  async function action(kind, options = {}) {
    const write = !['diff', 'log'].includes(kind)
    if (
      write &&
      !confirm(
        t('Confirm Git operation', '确认 Git 操作') +
          ' · ' +
          kind +
          ' ' +
          Object.values(options).join(' '),
      )
    )
      return
    setWorking(true)
    try {
      const r = await git({ action: kind, ...options, confirmed: write })
      if (kind === 'diff') {
        review({ ...r, path: options.path })
      } else if (kind === 'log') {
        setLog(r.output)
        show('log')
      } else {
        show('')
        setField('')
        reload((x) => x + 1)
        refresh()
        notify(r.output.slice(0, 150))
      }
    } catch (e) {
      notify(e.message)
    } finally {
      setWorking(false)
    }
  }
  const staged = repo?.files.filter((f) => ![' ', '?'].includes(f.status[0])) || []
  const changed = repo?.files.filter((f) => f.status[1] !== ' ') || []
  return (
    <aside className="inspector">
      <div className="row top">
        <h3>{t('Workspace', '工作区')}</h3>
        <IconButton title={t('Close', '关闭')} onClick={close}>
          <X />
        </IconButton>
      </div>
      <section>
        <div className="dir">
          <FolderOpen />
          {session.cwd}
        </div>
        <div className="row tools">
          <button
            className="branch"
            disabled={!repo}
            onClick={() => {
              setField('')
              show('branch')
            }}
          >
            <GitBranch />
            {repo?.branch || t('No branch', '无分支')}
            <ChevronDown />
          </button>
          <IconButton title={t('History', '提交历史')} disabled={!repo} onClick={() => action('log')}>
            <History />
          </IconButton>
          <IconButton title={t('Refresh', '刷新')} onClick={() => reload((x) => x + 1)}>
            <RefreshCw />
          </IconButton>
        </div>
        <div className="row">
          <h4>
            {t('Changes', '变更')} <small>{repo?.files.length || 0}</small>
          </h4>
          {working && <LoaderCircle className="spin" />}
        </div>
        {error ? (
          <p className="tiny muted">{error}</p>
        ) : repo && !repo.files.length ? (
          <div className="clean">
            <Check />
            {t('Working tree clean', '工作区无变更')}
          </div>
        ) : null}
        {[
          [false, changed],
          [true, staged],
        ].map(([stage, files]) =>
          files.length ? (
            <div className="files" key={String(stage)}>
              {stage && <div className="muted tiny">{t('STAGED', '已暂存')}</div>}
              {files.map((f) => (
                <div className="row" key={f.path}>
                  <button title={f.path} onClick={() => action('diff', { path: f.path, staged: stage })}>
                    <code>{f.status.trim()}</code>
                    <span>{f.path}</span>
                  </button>
                  <IconButton
                    disabled={disabled}
                    title={stage ? t('Unstage', '取消暂存') : t('Stage', '暂存')}
                    onClick={() => action(stage ? 'unstage' : 'stage', { path: f.path })}
                  >
                    {stage ? <Minus /> : <Plus />}
                  </IconButton>
                </div>
              ))}
            </div>
          ) : null,
        )}
        {staged.length > 0 && (
          <button
            className="secondary full"
            disabled={disabled}
            onClick={() => {
              setField('')
              show('commit')
            }}
          >
            <GitCommitHorizontal />
            {t('Commit staged', '提交暂存内容')}
          </button>
        )}
      </section>
      {ready && (
        <Context
          context={context}
          promptUsage={promptUsage}
          limit={db.limit}
          threshold={session.compact_percent}
          compacting={compacting}
        />
      )}
      <section>
        <KV live={stats.live} />
      </section>
      {dialog && (
        <Modal
          close={() => show('')}
          title={
            dialog === 'branch'
              ? t('Branches', '分支')
              : dialog === 'log'
                ? t('Commit history', '提交历史')
                : t('Commit staged changes', '提交暂存变更')
          }
        >
          {dialog === 'log' ? (
            <pre>{log}</pre>
          ) : (
            <>
              <div className="row inputrow">
                <input
                  autoFocus
                  value={field}
                  placeholder={
                    dialog === 'branch'
                      ? t('New branch name', '新分支名称')
                      : t('Commit message', '提交信息')
                  }
                  onChange={(e) => setField(e.target.value)}
                />
                <button
                  className="primary"
                  disabled={disabled || !field.trim()}
                  onClick={() =>
                    dialog === 'branch'
                      ? action('branch', { branch: field })
                      : action('commit', { message: field })
                  }
                >
                  {dialog === 'branch' ? t('Create', '创建') : t('Commit', '提交')}
                </button>
              </div>
              {dialog === 'branch' &&
                repo?.branches.map((branch) => (
                  <button
                    className="branchrow"
                    key={branch}
                    disabled={disabled || branch === repo.branch}
                    onClick={() => action('switch', { branch })}
                  >
                    <GitBranch />
                    {branch}
                    {branch === repo.branch && <Check />}
                  </button>
                ))}
              <p className="muted small">
                {t(
                  'Git actions affect every session using this working tree.',
                  'Git 操作影响所有使用此工作区的会话。',
                )}
              </p>
            </>
          )}
        </Modal>
      )}
    </aside>
  )
}
