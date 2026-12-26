import React, { useEffect, useRef, useState } from 'react'
import {
  ArrowUp,
  ChevronRight,
  Folder,
  FolderOpen,
  FolderPlus,
  House,
  LoaderCircle,
  MessageCircle,
  Plus,
  Search,
  ShieldAlert,
  Trash2,
} from 'lucide-react'
import { api, base, IconButton, Modal, useT } from './lib'
import './workspaces.css'

function AddWorkspace({ home, close, added }) {
  const t = useT(),
    input = useRef(null),
    [path, setPath] = useState(home),
    [listing, setListing] = useState(null),
    [active, setActive] = useState(-1),
    [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  const folders = listing?.folders || []
  const canAdd = path && !busy && listing && !listing.browse_only && !listing.partial
  useEffect(() => {
    input.current.focus()
    input.current.setSelectionRange(home.length, home.length)
  }, [])
  useEffect(() => {
    if (!path) return
    let stale = false
    const timer = setTimeout(async () => {
      try {
        const result = await api('workspaces/browse', { path })
        if (!stale) setListing(result)
      } catch {
        if (!stale) setListing({ unavailable: true })
      }
    }, 150)
    return () => {
      stale = true
      clearTimeout(timer)
    }
  }, [path])
  useEffect(() => {
    if (active >= 0)
      document.getElementById('folder-' + active)?.scrollIntoView({ block: 'nearest' })
  }, [active])
  function change(next) {
    if (next !== path) setListing(null)
    setPath(next)
    setActive(-1)
    setError('')
  }
  function choose(next) {
    change(next)
    input.current.focus()
    input.current.setSelectionRange(next.length, next.length)
  }
  function navigate(e) {
    if (!folders.length || e.nativeEvent.isComposing) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      const step = e.key === 'ArrowDown' ? 1 : -1
      const start = active < 0 && step < 0 ? 0 : active
      setActive((start + step + folders.length) % folders.length)
    } else if (e.key === 'Enter' && active >= 0) {
      e.preventDefault()
      choose(folders[active].path)
    }
  }
  function status() {
    if (!path) return t('Enter an absolute path.', '请输入绝对路径。')
    if (!listing) return t('Loading folders…', '正在加载目录…')
    if (listing.unavailable)
      return t('Cannot list this folder. Check the path and permissions.', '无法列出此目录，请检查路径和权限。')
    if (listing.truncated)
      return t('Showing the first 100 folders. Type to narrow the list.', '仅显示前 100 个目录，继续输入可缩小范围。')
    if (listing.browse_only)
      return t('Choose a project subfolder. This folder is for browsing only.', '请选择项目子目录。当前目录仅供浏览。')
    if (!folders.length)
      return listing.partial ? t('No matching folders.', '没有匹配的目录。') : t('No subfolders.', '没有子目录。')
    return t('Click a folder or use ↑ ↓ and Enter to open it.', '点击目录，或使用 ↑ ↓ 和回车键打开。')
  }
  async function submit(e) {
    e.preventDefault()
    if (!canAdd) return
    setBusy(true)
    try {
      const { root } = await api('workspaces', { path })
      await added(root)
    } catch (e) {
      setError(e.message)
      setBusy(false)
    }
  }
  return (
    <Modal title={t('Add workspace', '添加工作区')} close={close}>
      <form onSubmit={submit}>
        <label htmlFor="workspace-path">{t('Project folder on the server', '服务器上的项目目录')}</label>
        <div className="folderPath">
          <input
            ref={input}
            id="workspace-path"
            autoComplete="off"
            spellCheck={false}
            name="path"
            required
            disabled={busy}
            role="combobox"
            aria-autocomplete="list"
            aria-controls="folder-options"
            aria-expanded={folders.length > 0}
            aria-activedescendant={active >= 0 ? 'folder-' + active : undefined}
            value={path}
            onChange={(e) => change(e.target.value)}
            onKeyDown={navigate}
          />
          <IconButton title={t('Home folder', '主目录')} disabled={busy} onClick={() => choose(home)}>
            <House />
          </IconButton>
          <IconButton
            title={t('Parent folder', '上级目录')}
            disabled={busy || !listing?.parent}
            onClick={() => choose(listing.parent)}
          >
            <ArrowUp />
          </IconButton>
        </div>
        <div
          className="folderOptions"
          id="folder-options"
          role="listbox"
          aria-label={t('Subfolders', '子目录')}
          aria-busy={!!path && !listing}
        >
          {folders.map(({ name, path }, i) => (
            <button
              key={path}
              id={'folder-' + i}
              role="option"
              aria-selected={active === i}
              type="button"
              tabIndex={-1}
              disabled={busy}
              title={path}
              onClick={() => choose(path)}
            >
              <Folder />
              <span>{name}</span>
              <ChevronRight />
            </button>
          ))}
        </div>
        <div className="folderStatus" role="status">
          {status()}
        </div>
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
          <button className="primary" disabled={!canAdd}>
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
          home={db.home || db.root}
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
