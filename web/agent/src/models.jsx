import React, { useState, useEffect } from 'react'
import {
  Box,
  Cpu,
  Folder,
  FolderPlus,
  RefreshCw,
  Power,
  RotateCw,
  ArrowRightLeft,
  Check,
  X,
  Search,
  LoaderCircle,
} from 'lucide-react'
import { api, useT, IconButton, Modal, size } from './lib'
import './models.css'

const memory = (n) => (n ? size(n) : '0 GiB')
const gpuIds = (ids) => 'GPU ' + ids.join(', ')

function Capacity({ gpus, metal }) {
  const t = useT()
  const total = gpus.reduce((n, g) => n + g.total, 0),
    available = gpus.reduce((n, g) => n + g.free + g.reclaim, 0)
  if (!total)
    return (
      <div className="note">
        {t('GPU capacity unavailable. Switching is disabled.', '无法读取 GPU 容量，已禁用切换。')}
      </div>
    )
  return (
    <div className="capacity">
      <div className="modelLine">
        <strong>
          <Cpu />
          {metal
            ? t('Metal memory budget', 'Metal 内存预算')
            : `${gpus.length} ${t(gpus.length === 1 ? 'GPU' : 'GPUs', 'GPU')}`}{' '}
          · {memory(total)}
        </strong>
        <span>
          {memory(available)} {t('available after unload', '卸载后可用')}
        </span>
      </div>
      <div className="gpuList">
        {gpus.map((g) => (
          <div key={g.id}>
            <div className="modelLine">
              <b>GPU {g.id}</b>
              <span>
                {memory(g.free + g.reclaim)} / {memory(g.total)}
              </span>
            </div>
            <div className="gpuCapacity">
              <i style={{ width: (100 * g.free) / g.total + '%' }} />
              <i style={{ width: (100 * g.reclaim) / g.total + '%' }} />
            </div>
          </div>
        ))}
      </div>
      <div className="gpuKey">
        <span>{t('Free', '空闲')}</span>
        <span>{t('Released on switch', '切换时释放')}</span>
        <span>{t('Other usage', '其他占用')}</span>
      </div>
    </div>
  )
}
function Entry({ model: m, choose, busy }) {
  const t = useT()
  const required = m.required
    ? t(`Fits on ${m.required} GPU${m.required > 1 ? 's' : ''}`, `${m.required} 张 GPU 可容纳`)
    : m.gpu_bytes
      ? t('Does not fit', '容量不足')
      : t('Size unknown', '大小未知')
  const reason = {
    'Missing tokenizer': '缺少分词器',
    'Unsupported architecture': '不支持的架构',
    'Missing or incomplete weights': '权重缺失或不完整',
    'Missing GGUF shard': '缺少 GGUF 分片',
    'Mixed GGUF and safetensors directory': 'GGUF 与 safetensors 共用目录',
    'Invalid GGUF header': 'GGUF 文件头无效',
    'Unsupported GGUF metadata': '不支持的 GGUF 元数据',
    'Unsupported quantization for this build': '此版本不支持该量化格式',
    'Incomplete model configuration': '模型配置不完整',
    'Missing or invalid config.json': '配置文件缺失或无效',
  }[m.reason]
  return (
    <article className="modelEntry">
      <div>
        <div className="modelTitle">
          <b>{m.name}</b>
          <span className={'modelBadge ' + (m.supported ? 'valid' : '')}>
            {m.supported ? t('Supported', '支持') : t('Unsupported', '不支持')}
          </span>
          {m.current && <span className="modelBadge liveModel">{t('Active', '运行中')}</span>}
        </div>
        <div className="modelFacts">
          <b>{m.format.replace('Unquantized', t('Unquantized', '未量化'))}</b>
          <span>
            {size(m.gpu_bytes)} {t('GPU weights', 'GPU 权重')}
          </span>
          <span>{required}</span>
        </div>
        {m.reason ? (
          <small>{t(m.reason, reason || m.reason)}</small>
        ) : !m.current && m.required && !m.devices.length ? (
          <small>
            {t(
              'Unavailable with current GPU usage or server configuration',
              '当前 GPU 使用情况或服务配置不允许切换',
            )}
          </small>
        ) : null}
        <details>
          <summary>{t('Model details', '模型详情')}</summary>
          <div>
            {m.arch} · {size(m.bytes)} {t('on disk', '磁盘占用')}
          </div>
          {m.devices.length > 0 && <div>{gpuIds(m.devices)}</div>}
          <code>{m.path}</code>
        </details>
      </div>
      {m.devices.length > 0 && (
        <button
          className="secondary"
          disabled={busy}
          onClick={() => choose({ action: 'switch', model: m })}
        >
          <ArrowRightLeft />
          {t('Switch', '切换')}
        </button>
      )}
    </article>
  )
}

export function ServerSettings({ db, notify }) {
  const t = useT(),
    [data, setData] = useState(),
    [query, filter] = useState(''),
    [adding, add] = useState(false),
    [path, setPath] = useState(''),
    [busy, setBusy] = useState(false),
    [pending, ask] = useState(null),
    [status, setStatus] = useState(''),
    [eligible, setEligible] = useState(false)
  async function scan(change) {
    setBusy(true)
    try {
      if (change) {
        await api('models', change)
        setPath('')
        add(false)
      }
      setData(await api('models'))
    } catch (e) {
      notify(e.message)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    setStatus('')
    ask(null)
    setData(null)
    scan()
  }, [db.instance])
  const action = pending?.action,
    model = pending?.model
  const labels = {
    stop: t('Stop server', '停止服务'),
    restart: t('Restart server', '重启服务'),
    switch: t('Switch model', '切换模型'),
  }
  async function confirm() {
    setBusy(true)
    try {
      await api('server', {
        confirmed: true,
        action,
        instance: db.instance,
        model: model?.id,
        devices: model?.devices,
      })
      setStatus(action)
      ask(null)
    } catch (e) {
      ask(null)
      notify(e.message)
      await scan()
    }
  }
  const list = data?.models.filter(
    (m) =>
      (!eligible || m.devices.length) &&
      [m.name, m.path, m.format, m.arch].join(' ').toLowerCase().includes(query.trim().toLowerCase()),
  )
  const disabled = !db.managed || !!status
  return (
    <>
      <h3>{t('Inference server', '推理服务')}</h3>
      <section className="card modelServer">
        <div className="modelLine">
          <div className="modelNow">
            <Box />
            <div>
              <small>{t('Active model', '当前模型')}</small>
              <b>{db.model}</b>
            </div>
          </div>
          <div className="inline">
            <button
              className="secondary"
              disabled={disabled || !!pending}
              onClick={() => ask({ action: 'restart' })}
            >
              <RotateCw />
              {t('Restart', '重启')}
            </button>
            <button
              className="danger"
              disabled={disabled || !!pending}
              onClick={() => ask({ action: 'stop' })}
            >
              <Power />
              {t('Stop', '停止')}
            </button>
          </div>
        </div>
        {status ? (
          <div className="note" role="status">
            {status === 'stop' ? (
              t(
                'Shutdown requested. Start xInfer from the terminal to reconnect.',
                '已请求停止。请在终端中启动 xInfer 后重新连接。',
              )
            ) : (
              <strong>
                <LoaderCircle className="spin" />
                {t(
                  'Restarting. This workspace will reconnect when the model is ready.',
                  '正在重启，模型就绪后工作区将自动重新连接。',
                )}
              </strong>
            )}
          </div>
        ) : db.restored ? (
          <div className="note">
            {t(
              'The selected model failed to start. The previous model was restored. Check the server log for details.',
              '所选模型启动失败，已恢复之前的模型。请检查服务日志。',
            )}
          </div>
        ) : null}
        {data && <Capacity gpus={data.gpus} metal={data.metal} />}
      </section>
      <div className="row">
        <h3>
          {t('Model library', '模型库')} {data && <small>· {data.models.length}</small>}
        </h3>
        <div className="inline">
          <IconButton disabled={busy} title={t('Rescan models', '重新扫描模型')} onClick={() => scan()}>
            <RefreshCw className={busy && !status ? 'spin' : ''} />
          </IconButton>
          <button className="secondary" disabled={busy} onClick={() => add(!adding)}>
            <FolderPlus />
            {t('Add model cache folder', '添加模型缓存目录')}
          </button>
        </div>
      </div>
      <section className="card library">
        {data && (
          <>
            {[data.hub, ...data.folders].map((dir, i) => (
              <div key={dir + i} className="modelPath">
                <Folder />
                <code>{dir}</code>
                {i === 0 ? (
                  <small>Hugging Face</small>
                ) : (
                  <IconButton
                    disabled={busy}
                    title={t('Remove from discovery', '从扫描列表移除')}
                    onClick={() => scan({ path: dir, remove: true })}
                  >
                    <X />
                  </IconButton>
                )}
              </div>
            ))}
          </>
        )}
        {adding && (
          <form
            className="modelLine"
            onSubmit={(e) => {
              e.preventDefault()
              scan({ path })
            }}
          >
            <input
              required
              autoFocus
              value={path}
              placeholder={t(
                'Absolute path on this server, e.g. /data/models',
                '服务端绝对路径，如 /data/models',
              )}
              onChange={(e) => setPath(e.target.value)}
            />
            <button className="primary" disabled={busy || !path.trim()}>
              <Check />
              {t('Add', '添加')}
            </button>
            <div className="modelInfo">
              {t(
                'Scans this folder and its immediate subfolders. Removing a folder leaves the files intact.',
                '扫描此目录及其一级子目录。移除目录不会删除文件。',
              )}
            </div>
          </form>
        )}
        {!!data && (
          <>
            <div className="modelSearch">
              <div>
                <Search />
                <input
                  type="search"
                  value={query}
                  placeholder={t('Search models, formats or folders', '搜索模型、格式或目录')}
                  onChange={(e) => filter(e.target.value)}
                />
              </div>
              <button aria-pressed={eligible} onClick={() => setEligible(!eligible)}>
                {eligible && <Check />}
                {t('Ready to switch', '可切换')}
              </button>
            </div>
            <div className="modelInfo">
              {t(
                'Fit uses total capacity and estimated GPU weights plus 10% or 2 GiB per GPU, whichever is larger. Switching also checks available memory after unloading. Actual cache and workspace needs vary.',
                '容量判断按显存总量和预估 GPU 权重计算，每张卡预留 10% 或 2 GiB，取较大者。切换前还会检查卸载后的可用显存，实际缓存及工作空间占用可能不同。',
              )}
            </div>
            {data.truncated && (
              <div className="note">
                {t(
                  'Scan limit reached. Add a more specific folder to prioritize it.',
                  '已达到扫描上限，请添加更具体的目录优先扫描。',
                )}
              </div>
            )}
            {!data.single_node && (
              <div className="note">
                {t('Switching is available on single-node servers only.', '仅单节点服务支持模型切换。')}
              </div>
            )}
            <div className="modelResults">
              {list.map((m) => (
                <Entry key={m.id} model={m} busy={busy || disabled} choose={ask} />
              ))}
              {!list.length && <div className="note">{t('No matching models', '没有匹配的模型')}</div>}
            </div>
          </>
        )}
        {!data && (
          <div className="note">
            {busy
              ? t('Scanning local models…', '正在扫描本地模型…')
              : t('Scan unavailable. Try refreshing.', '扫描失败，请重试。')}
          </div>
        )}
      </section>
      {pending && (
        <Modal
          title={labels[action]}
          close={() => {
            if (!busy) ask(null)
          }}
        >
          <div>
            {action === 'stop'
              ? t(
                  'Stop inference, chat and the agent workspace? You’ll need to start xInfer again from the terminal.',
                  '确定停止推理、聊天和智能体工作区吗？需要在终端中重新启动 xInfer。',
                )
              : action === 'restart'
                ? t(
                    'Stop the current server and restart with the same model and settings?',
                    '确定停止当前服务并使用相同的模型和配置重启吗？',
                  )
                : t(
                    'Stop the current model and restart the server with the selected model?',
                    '确定停止当前模型并使用所选模型重启服务吗？',
                  )}
          </div>
          <div className="note">
            {db.model}
            {model && (
              <>
                <br />
                <strong>
                  → {model.name} · {model.format}
                </strong>
                <br />
                {gpuIds(model.devices)}
                <br />
                <code>{model.path}</code>
              </>
            )}
          </div>
          {db.sharing && <p>{t('Executor sharing will stop.', '执行器共享将停止。')}</p>}
          <div className="row deleteActions">
            <button className="secondary" disabled={busy} onClick={() => ask(null)}>
              {t('Cancel', '取消')}
            </button>
            <button
              className={action === 'stop' ? 'danger' : 'primary'}
              disabled={busy}
              onClick={confirm}
            >
              {busy && <LoaderCircle className="spin" />}
              {labels[action]}
            </button>
          </div>
        </Modal>
      )}
    </>
  )
}
