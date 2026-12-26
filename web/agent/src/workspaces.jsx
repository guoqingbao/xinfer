import React, { useEffect, useRef, useState } from 'react'
import {
  ChevronRight,
  Folder,
  FolderOpen,
  FolderPlus,
  LoaderCircle,
  MessageCircle,
  Plus,
  Search,
  ShieldAlert,
  Trash2,
} from 'lucide-react'
import { api, base, IconButton, Modal, useT } from './lib'
import './workspaces.css'

function AddWorkspace({ close, added }) {
  const t = useT(),
    [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  async function submit(e) {
    e.preventDefault()
    setBusy(true)
    try {
      const { root } = await api('workspaces', { path: new FormData(e.target).get('path').trim() })
      await added(root)
    } catch (e) {
      setError(e.message)
      setBusy(false)
    }
  }
  return (
    <Modal title={t('Add workspace', '添加工作区')} close={close}>
      <form onSubmit={submit}>
        <label>
          {t('Project folder on the server', '服务器上的项目目录')}
          <input autoFocus name="path" required placeholder="/home/user/project" />
        </label>
        <div className="note">
          {t(
            'Choose a trusted folder. Sessions in this workspace can use its files and Git repository.',
            '请选择可信目录。此工作区中的会话可以使用该目录下的文件和 Git 仓库。',
          )}
        </div>
        {error && (
          <p className="bad" role="alert">
            {error}
          </p>
        )}
        <div className="row deleteActions">
          <button type="button" className="secondary" onClick={close}>
            {t('Cancel', '取消')}
          </button>
          <button className="primary" disabled={busy}>
            {busy ? <LoaderCircle className="spin" /> : <FolderPlus />}
            {t('Add workspace', '添加工作区')}
          </button>
        </div>
      </form>
    </Modal>
  )
}

export function WorkspaceList({ db, workspace, active, drawer, create, open, refresh, confirmDelete }) {
  const t = useT(),
    [query, filter] = useState(''),
    [collapsed, setCollapsed] = useState({}),
    [adding, add] = useState(false)
  const list = useRef(null)
  useEffect(() => {
    const area = list.current
    if (!area?.clientHeight) return
    const selected = area.querySelector('.chosen') || area.querySelector('.workspaceHeading.current')
    selected?.scrollIntoView({ block: 'nearest' })
  }, [active, workspace, drawer])
  const term = query.trim().toLowerCase()
  const groups = new Map([db.root, ...(db.workspaces || [])].map((root) => [root, []]))
  for (const s of db.sessions) {
    const root = s.workspace || db.root
    if (!groups.has(root)) groups.set(root, [])
    if ([root, s.title, s.cwd].some((text) => text?.toLowerCase().includes(term)))
      groups.get(root).push(s)
  }
  const names = new Map()
  for (const root of groups.keys()) names.set(base(root), (names.get(base(root)) || 0) + 1)
  const visible = [...groups].filter(
    ([root, items]) => items.length || root.toLowerCase().includes(term),
  )
  function start(root) {
    filter('')
    setCollapsed((prev) => ({ ...prev, [root]: false }))
    create(root)
  }
  const label = t('Add workspace', '添加工作区')
  return (
    <>
      <div className="row recent">
        <span>{t('Workspaces', '工作区')}</span>
        <IconButton title={label} onClick={() => add(true)}>
          <FolderPlus />
        </IconButton>
      </div>
      <div className="workspaceSearch">
        <Search />
        <input
          type="search"
          className="search"
          placeholder={t('Search workspaces…', '搜索工作区或会话…')}
          value={query}
          onChange={(e) => filter(e.target.value)}
        />
      </div>
      <div className="sessions" ref={list}>
        {visible.map(([root, items]) => {
          const selected = workspace === root,
            expanded = !!term || !collapsed[root]
          const duplicate = names.get(base(root)) > 1
          const Icon = selected ? FolderOpen : Folder
          return (
            <section key={root} className="workspaceGroup" aria-label={root}>
              <div className={'workspaceHeading' + (selected ? ' current' : '')}>
                <button
                  title={root}
                  className="workspaceToggle"
                  aria-expanded={expanded}
                  onClick={() => {
                    filter('')
                    setCollapsed((prev) => ({ ...prev, [root]: expanded }))
                  }}
                >
                  <ChevronRight />
                  <Icon />
                  <span className={duplicate ? 'workspacePath' : undefined}>
                    <bdi>{duplicate ? root : base(root)}</bdi>
                  </span>
                  <em>{items.length}</em>
                </button>
                <IconButton
                  title={t('New session in ', '新建会话 · ') + root}
                  onClick={() => start(root)}
                >
                  <Plus />
                </IconButton>
              </div>
              {expanded && (
                <div className="workspaceItems">
                  {items.map((s) => (
                    <div key={s.id} className={'sessionRow ' + (active === s.id ? 'chosen' : '')}>
                      <button className="session" onClick={() => open(s.id)} title={s.title || s.cwd}>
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
                      <IconButton
                        title={
                          db.jobs[s.id]
                            ? t('Stop the session before deleting it', '请先停止会话再删除')
                            : t('Delete session', '删除会话')
                        }
                        aria-label={t('Delete session', '删除会话') + ' · ' + (s.title || s.cwd)}
                        disabled={!!db.jobs[s.id]}
                        onClick={() => confirmDelete(s.id)}
                      >
                        <Trash2 />
                      </IconButton>
                    </div>
                  ))}
                  {!items.length && (
                    <button className="emptyWorkspace" onClick={() => start(root)}>
                      <Plus />
                      {t('Start a session', '开始会话')}
                    </button>
                  )}
                </div>
              )}
            </section>
          )
        })}
        {!visible.length && (
          <p className="muted small">
            {t('No matching workspaces or sessions', '没有匹配的工作区或会话')}
          </p>
        )}
      </div>
      {adding && (
        <AddWorkspace
          close={() => add(false)}
          added={async (root) => {
            await refresh()
            add(false)
            start(root)
          }}
        />
      )}
    </>
  )
}
