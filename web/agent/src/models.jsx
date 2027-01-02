import React, { useState, useEffect } from 'react'
import {
  Box,
  Zap,
  Cpu,
  HardDrive,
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
function DraftOptions({ model, choose, busy }) {
  const t = useT()
  if (!model?.drafts?.length) return null
  return (
    <div className="draftOptions">
      <strong>
        <Zap />
        {model.drafts.some((draft) => draft.devices.length)
          ? t('DFlash2 available', '可用 DFlash2 加速')
          : t('Matching DFlash2 draft', '匹配的 DFlash2 草稿模型')}
      </strong>
      {model.drafts.map((draft) => (
        <div key={draft.id} className="modelLine">
          <div className="draftName">
            <b title={draft.path}>{draft.name}</b>
            <div>
              {size(draft.bytes)} ·{' '}
              {t(`Up to ${draft.proposals} draft tokens`, `最多预测 ${draft.proposals} 个 token`)}
            </div>
            {!draft.devices.length && (
              <div>
                {t(
                  'Unavailable with current memory or server settings',
                  '当前显存或服务配置不允许启用',
                )}
              </div>
            )}
          </div>
          {!!draft.devices.length && (
            <button
              className={model.current ? 'primary' : 'secondary'}
              disabled={busy}
              onClick={() => choose({ action: 'switch', model, draft })}
            >
              {model.current ? <RotateCw /> : <ArrowRightLeft />}
              {model.current
                ? t('Restart with DFlash2', '重启并启用 DFlash2')
                : t('Switch with DFlash2', '切换并启用 DFlash2')}
            </button>
          )}
        </div>
      ))}
    </div>
  )
}

function WeightSplit({ model, index, update, busy }) {
  const t = useT()
  const plan = model.offload
  const disk = plan.backend === 'disk'
  const max = plan.choices.length - 1
  const gpu = plan.choices[index].gpu_bytes
  const pinned = plan.cpu_dense ? model.gpu_bytes - gpu : plan.bank_bytes
  const percent = (bytes) => Math.round((100 * bytes) / model.gpu_bytes)
  const label = t('Weights on GPU', 'GPU 常驻权重')
  return (
    <section className="weightSplit">
      <div className="modelLine">
        <strong>{label}</strong>
        <button className="autoSplit" disabled={busy || index === max} onClick={() => update(max)}>
          {index === max ? t('Recommended', '推荐') : t('Use recommended', '恢复推荐值')}
        </button>
      </div>
      <div className="modelLine splitValues" aria-live="polite">
        <b>
          GPU · {size(gpu)} ({percent(gpu)}%)
        </b>
        <b>
          {disk ? t('Disk', '磁盘') : t('CPU', 'CPU')} · {size(model.gpu_bytes - gpu)} (
          {100 - percent(gpu)}%)
        </b>
      </div>
      <input
        type="range"
        aria-label={label}
        aria-valuetext={size(gpu) + ' · ' + percent(gpu) + '%'}
        min={0}
        max={max}
        step={1}
        value={index}
        disabled={busy || !max}
        onChange={(e) => update(Number(e.target.value))}
      />
      <div className="modelLine splitLimits">
        <span>
          {size(plan.choices[0].gpu_bytes)} {t('minimum', '下限')}
        </span>
        <span>
          {size(plan.choices[max].gpu_bytes)} {t('maximum', '上限')}
        </span>
      </div>
      <dl>
        <div>
          <dt>{t('GPU budget after unload', '卸载后 GPU 预算')}</dt>
          <dd>{size(plan.available)}</dd>
        </div>
        <div>
          <dt>{t('Left for cache and workspace', '缓存与工作区余量')}</dt>
          <dd>{memory(plan.available - gpu)}</dd>
        </div>
        {!disk && (
          <>
            <div>
              <dt>{t('Available CPU RAM', '可用 CPU 内存')}</dt>
              <dd>{size(plan.host_available)}</dd>
            </div>
            <div>
              <dt>{t('CPU RAM after offload', '卸载后剩余内存')}</dt>
              <dd>{memory(plan.host_available - pinned)}</dd>
            </div>
          </>
        )}
      </dl>
      <small>
        {disk
          ? t(
              'Weights stream from disk on demand. A local SSD and more GPU memory usually improve speed.',
              '按需读取磁盘上的量化权重。建议使用本地固态硬盘。GPU 常驻权重越多，生成通常越快。',
            )
          : plan.cpu_dense
            ? t(
                'Offloaded layers stay in CPU RAM and transfer to the GPU for each pass. Keeping more layers on the GPU reduces transfers.',
                '卸载的层保留在 CPU 内存中，每次推理时传到 GPU。常驻 GPU 的层越多，传输越少。',
              )
            : t(
                `CPU RAM holds all ${size(plan.bank_bytes)} of expert weights, including cached copies. A larger GPU cache reduces transfers.`,
                `CPU 内存保留全部 ${size(plan.bank_bytes)} 专家权重，包括已缓存的部分。增加 GPU 缓存可减少传输。`,
              )}
      </small>
    </section>
  )
}

function Entry({ model: m, choose, busy, metal }) {
  const t = useT()
  const plan = m.offload
  const canOffload = !!plan?.choices.length
  const disk = plan?.backend === 'disk'
  const recommended = plan?.choices.at(-1)?.gpu_bytes
  const button = canOffload && (
    <button
      className="secondary"
      disabled={busy}
      onClick={() => choose({ action: 'switch', model: m, index: plan.choices.length - 1 })}
    >
      {disk ? <HardDrive /> : <Cpu />}
      {disk
        ? t('Disk offload', '磁盘卸载')
        : plan.automatic
          ? t('Switch with CPU offload', '切换并使用 CPU 卸载')
          : t('CPU offload', 'CPU 卸载')}
    </button>
  )
  const required =
    canOffload && !m.devices.length
      ? t('Fits with offload', '可卸载部分权重后运行')
      : m.required
        ? t(`Fits on ${m.required} GPU${m.required > 1 ? 's' : ''}`, `${m.required} 张 GPU 可容纳`)
        : m.gpu_bytes
          ? t('Does not fit', '容量不足')
          : t('Size unknown', '大小未知')
  const reason = {
    'Requires a DFlash2 checkpoint': '此版本仅支持 DFlash2 草稿模型',
    'Incomplete draft configuration': '草稿模型配置不完整',
    'No matching target in the library': '模型库中没有匹配的主模型',
    'Missing tokenizer': '缺少分词器',
    'Unsupported architecture': '不支持的架构',
    'Missing or incomplete weights': '权重缺失或不完整',
    'Missing GGUF shard': '缺少 GGUF 分片',
    'Invalid GGUF shard': 'GGUF 分片无效',
    'Inconsistent GGUF tensor count': 'GGUF 张量数量不一致',
    'Missing or invalid DeepSeek Engram': 'DeepSeek Engram 文件缺失或无效',
    'Multiple matching DeepSeek Engram files': '有多个匹配的 DeepSeek Engram 文件',
    'Invalid Qwen4 PLE table': 'Qwen4 PLE 表无效',
    'Missing feed-forward weights': '缺少前馈网络权重',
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
            {m.draft_kind
              ? t(m.draft_kind + ' draft', m.draft_kind + ' 草稿模型')
              : m.supported
                ? t('Supported', '支持')
                : t('Unsupported', '不支持')}
          </span>
          {m.current && <span className="modelBadge liveModel">{t('Active', '运行中')}</span>}
        </div>
        <div className="modelFacts">
          <b>{m.format.replace('Unquantized', t('Unquantized', '未量化'))}</b>
          {!!m.gpu_bytes && (
            <span>
              {size(m.gpu_bytes)}{' '}
              {plan || m.engram || m.resident_bytes != null
                ? t('weights', '权重')
                : t('GPU weights', 'GPU 权重')}
            </span>
          )}
          {m.shards?.length > 1 && (
            <span>{t(`${m.shards.length} GGUF shards`, `${m.shards.length} 个 GGUF 分片`)}</span>
          )}
          {!m.gpu_bytes && !!m.bytes && <span>{size(m.bytes)} {t('on disk', '磁盘占用')}</span>}
          {m.ple && <span>PLE · {size(m.bytes - m.gpu_bytes)}</span>}
          {m.engram && <span>Engram</span>}
          {m.dspark && <span>DSpark-3</span>}
          {m.resident_bytes != null ? (
            <span>
              GPU · {size(m.resident_bytes)} · {metal ? t('Disk', '磁盘') : 'CPU'}{' '}
              {size(m.gpu_bytes - m.resident_bytes)}
            </span>
          ) : (
            !m.draft_kind && (m.gpu_bytes > 0 || m.engram || !m.bytes) && <span>{required}</span>
          )}
        </div>
        {m.reason ? (
          <small>{t(m.reason, reason || m.reason)}</small>
        ) : plan?.automatic && canOffload ? (
          <small>{t('Expert cache size is set automatically at startup.', '启动时自动设置专家缓存大小。')}</small>
        ) : plan && !m.devices.length ? (
          <small>
            {canOffload
              ? t(
                  `Recommended · ${size(recommended)} on GPU · ${size(m.gpu_bytes - recommended)} on ${disk ? 'disk' : 'CPU'}`,
                  `推荐 · GPU 常驻 ${size(recommended)} · ${disk ? '磁盘' : 'CPU'} 卸载 ${size(m.gpu_bytes - recommended)}`,
                )
              : plan.host_short && plan.cpu_dense
                ? t(
                    `Insufficient CPU RAM for offloaded layers and working space. ${memory(plan.host_available)} available.`,
                    `卸载所需 CPU 内存不足，可用 ${memory(plan.host_available)}。`,
                  )
                : plan.host_short
                  ? t(
                      `CPU offload needs ${size(plan.bank_bytes)} for experts plus working space. ${memory(plan.host_available)} available.`,
                      `CPU 卸载需要 ${size(plan.bank_bytes)} 专家内存和额外工作空间。当前可用 ${memory(plan.host_available)}。`,
                    )
                  : t(
                      `Needs at least ${size(plan.minimum_gpu)} of GPU weights plus working space after unloading.`,
                      `卸载后至少需要 ${size(plan.minimum_gpu)} 的 GPU 常驻权重和额外工作空间。`,
                    )}
          </small>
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
          {canOffload && !m.devices.length && <div>{gpuIds(plan.devices)}</div>}
          {m.shards?.length > 1
            ? m.shards.map((path) => <code key={path}>{path === m.ple && 'PLE · '}{path}</code>)
            : <code>{m.path}</code>}
          {m.engram && <code>Engram · {m.engram}</code>}
          {m.dspark && <code>DSpark-3 · {m.dspark}</code>}
          {!!m.devices.length && button}
        </details>
        {!m.current && <DraftOptions model={m} choose={choose} busy={busy} />}
      </div>
      {!m.devices.length && button}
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
    [source, setSource] = useState(null),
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
    setSource(null)
    scan()
  }, [db.instance])
  const action = pending?.action,
    model = pending?.model,
    draft = pending?.draft,
    plan = pending?.index != null ? model.offload : null,
    current = data?.models.find((m) => m.current)
  const tabs = [
    ['huggingface', 'Hugging Face', [data?.hub]],
    ['modelscope', 'ModelScope', [data?.modelscope]],
    ['custom', t('Folders', '自定义目录'), data?.folders],
  ]
  const active = source ?? current?.source ?? data?.models[0]?.source ?? 'huggingface'
  const paths = tabs.find(([id]) => id === active)[2]
  function selectSource(id) {
    setSource(id)
    filter('')
    add(false)
  }
  const cache = db.fp8 ? 'FP8' : 'Q8_0'
  const cacheAction = db.fp8 ? 'set_fp8' : 'set_q8_0'
  const cacheEnabled = db.fp8?.enabled ?? db.q8_0
  const interruption = t(
    'This interrupts active inference and agent turns and cancels pending approvals.',
    '正在进行的推理和智能体任务将中断，待审批的操作将取消。',
  )
  const labels = {
    stop: t('Stop server', '停止服务'),
    restart: t('Restart server', '重启服务'),
    set_engram: pending?.enabled
      ? t('Load all Engram weights into RAM', '将全部 Engram 权重载入内存')
      : t('Use the suggested Engram cache', '使用建议的 Engram 缓存'),
    [cacheAction]: pending?.enabled
      ? t('Restart with ' + cache, '重启并启用 ' + cache)
      : t('Restart without ' + cache, '重启并关闭 ' + cache),
    switch: plan
      ? plan.backend === 'disk'
        ? t('Switch with disk offload', '切换并使用磁盘卸载')
        : t('Switch with CPU offload', '切换并使用 CPU 卸载')
      : draft
        ? model.current
          ? t('Restart with DFlash2', '重启并启用 DFlash2')
          : t('Switch with DFlash2', '切换并启用 DFlash2')
        : t('Switch model', '切换模型'),
  }
  async function confirm() {
    setBusy(true)
    try {
      await api('server', {
        confirmed: true,
        action,
        instance: db.instance,
        enabled: pending.enabled,
        model: model?.id,
        draft: draft?.id,
        devices: plan?.devices ?? draft?.devices ?? model?.devices,
        offload: plan?.choices[pending.index].value,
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
      m.source === active &&
      (!eligible ||
        m.devices.length ||
        m.offload?.devices.length ||
        m.drafts?.some((d) => d.devices.length)) &&
      [
        m.name,
        m.path,
        m.format,
        m.arch,
        m.draft_kind,
        m.engram,
        m.dspark,
        m.ple && 'PLE',
        ...(m.shards || []),
        ...(m.drafts || []).flatMap((d) => ['DFlash2', d.name, d.path]),
      ]
        .join(' ')
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
  )
  const afterStop = db.desktop
    ? t('The app will return to model selection.', '应用将返回模型选择界面。')
    : t('Start xInfer from the terminal to reconnect.', '请在终端中重新启动 xInfer 后再连接。')
  const preloaded = data?.engram_preloaded_bytes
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
        {typeof cacheEnabled === 'boolean' && (
          <div className="modelLine cacheOption">
            <div>
              <strong>{t('Quantized KV cache', '量化 KV 缓存')}</strong>
              <small>
                {db.fp8 && (
                  <>
                    FP8 · {[...new Set(db.fp8.ranks.map((r) => 'SM' + r.sm + ' · ' + r.backend))].join(', ')}
                    <br />
                  </>
                )}
                {db.fp8?.ranks.some((r) => r.software)
                  ? t('Software FP8 saves memory but may slow inference. Restart required.',
                      '软件 FP8 可节省显存，但可能降低推理速度。更改后需重启。')
                  : t(cache + ' uses less memory per token. Changes require a restart.',
                      cache + ' 可减少每个 token 的内存占用。更改后需重启服务。')}
              </small>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={cacheEnabled}
              aria-label={t('Quantized KV cache', '量化 KV 缓存')}
              disabled={disabled || !!pending || busy}
              onClick={() => ask({ action: cacheAction, enabled: !cacheEnabled })}
            >
              {cacheEnabled ? t('On · ' + cache, '已开启 · ' + cache) : t('Off · Auto', '已关闭 · 自动')}
              <span aria-hidden="true" />
            </button>
          </div>
        )}
        {(preloaded != null || data?.engram_suggested_mib != null) && (
          <div className="draftOptions">
            <strong><Cpu />{t('Engram host memory', 'Engram 主机内存')}</strong>
            {preloaded != null ? (
              <strong>
                <Check />
                {t('All Engram weights preloaded into RAM', '全部 Engram 权重已预载入内存')} · {memory(preloaded)}
              </strong>
            ) : (
              <small>
                {t('Cache rows on demand using 20% of available RAM, or load all weights at startup. Both options restart the server.',
                   '按需缓存，使用 20% 的可用内存，或在启动时载入全部权重。两种操作均会重启服务。')}
              </small>
            )}
            {data.engram_suggested_mib != null && (
              <div className="modelLine">
                <button className="secondary" disabled={disabled || busy || !!pending}
                  onClick={() => ask({ action: 'set_engram', enabled: false })}>
                  {preloaded != null ? t('Switch to on-demand cache', '切换至按需缓存') : t('Cache', '缓存')} · {memory(data.engram_suggested_mib * 1048576)}
                </button>
                {preloaded == null && (
                  <button className="secondary" disabled={disabled || busy || !!pending}
                    onClick={() => ask({ action: 'set_engram', enabled: true })}>
                    {t('Load all into RAM', '全部载入内存')}
                  </button>
                )}
              </div>
            )}
          </div>
        )}
        {data?.active_draft ? (
          <div className="draftOptions">
            <strong>
              <Zap />
              {data.dspark_tokens
                ? t('DSpark-3 loaded', 'DSpark-3 已加载')
                : t('DFlash2 active', 'DFlash2 已启用')}
            </strong>
            {data.dspark_tokens && (
              <small>
                {t(
                  `Adaptive · Up to ${data.dspark_tokens} draft tokens per step`,
                  `自适应 · 每步最多提议 ${data.dspark_tokens} 个 token`,
                )}
                <br />
                {t('DSpark supports greedy decoding and temperature, top-p and top-k sampling.',
                   'DSpark 支持贪心解码以及温度、top-p 和 top-k 采样。')}
              </small>
            )}
            <code>{data.active_draft}</code>
          </div>
        ) : (
          <DraftOptions model={current} choose={ask} busy={busy || disabled || !!pending} />
        )}
        {status ? (
          <div className="note" role="status">
            {status === 'stop' ? (
              t('Shutdown requested. ', '已请求停止。') + afterStop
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
              'Startup failed. The previous model and settings were restored. Check the server log for details.',
              '启动失败，已恢复之前的模型和设置。请检查服务日志。',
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
          <IconButton
            disabled={busy}
            title={t('Rescan models', '重新扫描模型')}
            onClick={() => scan()}
          >
            <RefreshCw className={busy && !status ? 'spin' : ''} />
          </IconButton>
          <button className="secondary" disabled={busy} onClick={() => { selectSource('custom'); add(!adding) }}>
            <FolderPlus />
            {t('Add model cache folder', '添加模型缓存目录')}
          </button>
        </div>
      </div>
      <section className="card library">
        {data && (
          <>
            <div className="modelTabs" role="tablist" aria-label={t('Model sources', '模型来源')}>
              {tabs.map(([id, label], i) => (
                <button key={id} type="button" role="tab" id={'source-' + id}
                  aria-selected={active === id} tabIndex={active === id ? 0 : -1}
                  aria-controls="model-list"
                  onClick={() => selectSource(id)}
                  onKeyDown={(e) => {
                    const next = { ArrowLeft: (i + 2) % 3, ArrowRight: (i + 1) % 3, Home: 0, End: 2 }[e.key]
                    if (next == null) return
                    e.preventDefault()
                    selectSource(tabs[next][0])
                    e.currentTarget.parentElement.children[next].focus()
                  }}>
                  {label}
                  <span>{data.models.filter((m) => m.source === id).length}</span>
                </button>
              ))}
            </div>
            {paths.map((dir) => (
              <div key={dir} className="modelPath">
                <Folder />
                <code>{dir}</code>
                {active === 'custom' && (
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
                'Switching checks memory after unload and reserves at least 2 GiB or 10% per GPU. When a model fits, optional offload is under Model details. All sizes are estimates.',
                '切换前检查卸载后的可用显存，每张卡预留 10% 或 2 GiB，取较大者。可完整加载的模型在详情中显示可选卸载方式。所有数值均为估算。',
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
                {t(
                  'Switching is available on single-node servers only.',
                  '仅单节点服务支持模型切换。',
                )}
              </div>
            )}
            <div className="modelResults" role="tabpanel" id="model-list" aria-labelledby={'source-' + active}>
              {list.map((m) => (
                <Entry
                  metal={data.metal}
                  key={m.id}
                  model={m}
                  busy={busy || disabled}
                  choose={ask}
                />
              ))}
              {!list.length && (
                <div className="note">{t('No matching models', '没有匹配的模型')}</div>
              )}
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
              ? t('Stop the server?', '确定停止服务吗？')
              : action === 'set_engram'
                ? pending.enabled
                  ? t('Restart and preload the complete Engram tables? Startup may take several minutes and requires enough available RAM.',
                      '重启并预载全部 Engram 表？需要足够的可用内存，启动可能需要几分钟。')
                  : t('Restart and use 20% of available RAM for Engram? The cache size is recalculated on confirmation.',
                      '重启并使用 20% 可用内存作为 Engram 缓存？确认时将重新计算缓存大小。')
              : action === cacheAction
                ? t(
                    'Restart this model to change the KV cache? All other launch settings will stay the same.',
                    '重启当前模型以更改 KV 缓存？其他启动设置将保持不变。',
                  )
              : draft
                ? model.current
                  ? t(
                      'Restart the current model with this draft? Your other launch settings will be preserved.',
                      '使用此草稿模型重启当前模型？其他启动设置将保留。',
                    )
                  : t(
                      'Switch to this model and enable the selected DFlash2 draft?',
                      '切换到此模型并启用所选 DFlash2 草稿模型？',
                    )
                : action === 'restart'
                  ? t(
                      'Restart with the same model and settings?',
                      '确定使用相同的模型和配置重启服务吗？',
                    )
                  : t(
                      'Stop the current model and restart the server with the selected model?',
                      '确定停止当前模型并使用所选模型重启服务吗？',
                    )}
          </div>
          {['stop', 'restart', 'switch'].includes(action) && (
            <p>{interruption}{action === 'stop' && ' ' + afterStop}</p>
          )}
          <div className="note">
            {db.model}
            {action === cacheAction && (
              <>
                <br />
                <strong>
                  {t('KV cache', 'KV 缓存')} · {pending.enabled ? 'Auto → ' + cache : cache + ' → Auto'}
                </strong>
              </>
            )}
            {model && (
              <>
                <br />
                <strong>
                  → {model.name} · {model.format}
                </strong>
                <br />
                {gpuIds(plan?.devices ?? draft?.devices ?? model.devices)}
                {plan ? (
                  <details className="splitPath">
                    <summary>{t('Model path', '模型路径')}</summary>
                    <code>{model.path}</code>
                  </details>
                ) : (
                  <>
                    <br />
                    <code>{model.path}</code>
                  </>
                )}
                {model.ple && <code>PLE · {model.ple}</code>}
                {model.engram && <code>Engram · {model.engram}</code>}
                {model.dspark && <code>DSpark-3 · {model.dspark}</code>}
                {draft && (
                  <>
                    <br />
                    <strong>DFlash2 · {draft.name}</strong>
                    <br />
                    <code>{draft.path}</code>
                  </>
                )}
              </>
            )}
          </div>
          {plan?.automatic && (
            <p>{t('The runner sizes the expert cache after loading the model and reserving memory for context.',
                '运行器加载模型并预留上下文内存后，会自动设置专家缓存大小。')}</p>
          )}
          {plan && !plan.automatic && (
            <WeightSplit
              model={model}
              index={pending.index}
              busy={busy}
              update={(index) => ask({ ...pending, index })}
            />
          )}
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
