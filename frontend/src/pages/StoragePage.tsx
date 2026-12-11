import { useEffect, useMemo, useRef, useState, type CSSProperties, type DragEvent, type FormEvent } from 'react'
import { AlertTriangle, ArrowLeftRight, ArrowRight, Database, DownloadCloud, GripVertical, HardDrive, Plus, RefreshCw, Search, Square, Trash2, X } from 'lucide-react'
import { api } from '../api/client'
import type {
  CreateStorageTransferInput,
  StorageDiskCandidate,
  StorageDrive,
  StorageModel,
  StorageNode,
  StorageNodeDisksResponse,
  StorageTransferJob,
} from '../api/types'
import { Button, EmptyState, ErrorState, LoadingState, PageHeader, Panel, Status } from '../components/ui'
import { useConfirmDialog } from '../components/useConfirmDialog'
import { useResource } from '../hooks/useResource'
import { formatBytes } from '../utils/format'

const DEFAULT_DRIVE_ID = 'default'

type DraggedModel = {
  modelId: string
  sourceNodeId: string
  sourceNodeName: string
  sourceDriveId: string
  sourceDriveLabel: string
}

type TransferEndpoint = {
  key: string
  nodeId: string
  nodeName: string
  driveId: string
  driveLabel: string
  isPrimary: boolean
  multiDrive: boolean
  online: boolean
  models: StorageModel[]
  freeSize?: number | null
  totalSize?: number | null
}

function endpointKey(nodeId: string, driveId = DEFAULT_DRIVE_ID) {
  return driveId === DEFAULT_DRIVE_ID ? nodeId : `${nodeId}::${driveId}`
}

function nodeDrives(node: StorageNode): StorageDrive[] {
  if (node.drives && node.drives.length > 0) {
    return node.drives.map((drive) => ({
      ...drive,
      id: drive.id || DEFAULT_DRIVE_ID,
      label: drive.label || (drive.id === DEFAULT_DRIVE_ID ? 'Primary' : drive.id),
      models: [...drive.models].sort(compareModels),
    }))
  }
  return [{
    id: DEFAULT_DRIVE_ID,
    label: 'Primary',
    is_primary: true,
    free_size: node.free_size,
    total_size: node.total_size,
    models: [...node.models].sort(compareModels),
  }]
}

function compareModelIdsDescending(leftModelId: string, rightModelId: string) {
  return rightModelId.localeCompare(leftModelId, undefined, {
    numeric: true,
    sensitivity: 'base',
  })
}

function effectiveModelSize(model: StorageModel) {
  return model.resolved_size_bytes ?? model.size_bytes
}

function modelCapacityBytes(model: StorageModel) {
  if (model.externally_managed) return 0
  return model.cache_mount_size_bytes ?? effectiveModelSize(model)
}

function modelLinkNotice(model: StorageModel) {
  const parts: string[] = []
  if (model.linked_outside_cache) parts.push('Weights linked outside cache')
  if (model.resolved_size_truncated) parts.push('reported size is a lower bound')
  const dangling = model.dangling_file_count ?? 0
  if (dangling) parts.push(`${dangling} broken link${dangling === 1 ? '' : 's'}`)
  return parts.length ? ` · ${parts.join(', ')}` : ''
}

function modelSizeText(model: StorageModel) {
  return model.partial && model.expected_size_bytes
    ? `${formatBytes(effectiveModelSize(model))} of ${formatBytes(model.expected_size_bytes)}`
    : formatBytes(effectiveModelSize(model))
}

function compareModels(left: StorageModel, right: StorageModel) {
  return effectiveModelSize(right) - effectiveModelSize(left) || compareModelIdsDescending(left.model_id, right.model_id)
}

function isPartialModel(model: StorageModel) {
  return model.partial === true
}

function isTransferableModel(model: StorageModel) {
  return !isPartialModel(model) && model.transferable !== false
}

function formatTimestamp(value?: string | number) {
  if (!value) return 'Not reported'
  const date = new Date(typeof value === 'number' && value < 1_000_000_000_000 ? value * 1000 : value)
  return Number.isNaN(date.valueOf())
    ? value
    : new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(date)
}

function jobProgress(job: StorageTransferJob) {
  const reported = job.progress === undefined ? Number.NaN : job.progress <= 1 ? job.progress * 100 : job.progress
  const measured = job.bytes_total > 0 ? (job.bytes_transferred / job.bytes_total) * 100 : 0
  return Math.max(0, Math.min(100, Number.isFinite(reported) ? reported : measured))
}

function finalizationLabel(job: StorageTransferJob) {
  switch (job.phase) {
    case 'syncing': return 'Syncing model files to disk'
    case 'extracting': return 'Extracting model cache'
    case 'validating': return 'Validating model cache'
    case 'registering': return 'Registering model cache'
    case 'verifying': return 'Verifying model inventory'
    case 'cleaning_source': return 'Removing source copy after verification'
    case 'finalizing': return 'Finalizing receiver'
    default: return 'Finalizing model cache'
  }
}

function isFinalizing(job: StorageTransferJob) {
  if (job.status.toLowerCase() !== 'running' || job.kind === 'download') return false
  if (job.phase) return ['syncing', 'extracting', 'validating', 'registering', 'verifying', 'cleaning_source', 'finalizing'].includes(job.phase)
  return job.bytes_total > 0 && job.bytes_transferred >= job.bytes_total
}

function formatProgress(value: number) {
  const rounded = Math.round(value * 10) / 10
  return Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)
}

function timestampValue(value?: string | number) {
  if (!value) return 0
  const timestamp = new Date(typeof value === 'number' && value < 1_000_000_000_000 ? value * 1000 : value).valueOf()
  return Number.isFinite(timestamp) ? timestamp : 0
}

function compareJobsNewestFirst(left: StorageTransferJob, right: StorageTransferJob) {
  return timestampValue(right.created_at) - timestampValue(left.created_at) || right.id.localeCompare(left.id)
}

function formatTransferRate(job: StorageTransferJob) {
  if (!job.bytes_per_second || job.bytes_per_second <= 0) return undefined
  const units = ['B/s', 'KB/s', 'MB/s', 'GB/s', 'TB/s']
  const exponent = Math.max(0, Math.min(
    Math.floor(Math.log10(job.bytes_per_second) / 3),
    units.length - 1,
  ))
  const rate = job.bytes_per_second / 1000 ** exponent
  const digits = rate >= 100 ? 0 : rate >= 10 ? 1 : 2
  return `${rate.toFixed(digits)} ${units[exponent]}`
}

function transferRateText(job: StorageTransferJob) {
  if (job.phase === 'canceling') return ''
  const rate = formatTransferRate(job)
  if (rate) return ` · ${rate}`
  return job.status.toLowerCase() === 'running' && !isFinalizing(job)
    ? ' · Measuring speed…'
    : ''
}

function SmoothProgress({ value, label }: { value: number; label: string }) {
  const progress = Math.max(0, Math.min(100, value))
  return <div
    className="storage-progress"
    role="progressbar"
    aria-label={label}
    aria-valuemin={0}
    aria-valuemax={100}
    aria-valuenow={Math.round(progress * 10) / 10}
  ><span style={{ transform: `scaleX(${progress / 100})` }} /></div>
}

function FinalizationProgress({ label }: { label: string }) {
  return <div className="storage-progress storage-progress-indeterminate" role="progressbar" aria-label={`${label} progress`} aria-valuetext={label}><span /></div>
}

function isActive(job: StorageTransferJob) {
  return !['completed', 'failed', 'cancelled', 'canceled'].includes(job.status.toLowerCase())
}

function isSelectiveDownload(job: StorageTransferJob) {
  return (job.selected_files?.length ?? 0) > 0
}

function JobCancelButton({ job, stopping, busy, onCancel }: { job: StorageTransferJob; stopping: boolean; busy: boolean; onCancel: () => void }) {
  if (!isActive(job)) return null
  const download = job.kind === 'download'
  const selective = download && isSelectiveDownload(job)
  const blocked = download && job.status.toLowerCase() === 'running' && job.download_cancelable !== true && !stopping
  const label = stopping ? 'Stopping...' : download ? job.phase === 'canceling' && job.error ? 'Retry stop' : 'Stop download' : `Cancel ${job.kind ?? 'transfer'}`
  const iconOnly = download && !stopping && !(job.phase === 'canceling' && job.error)
  return <Button variant="tertiary" className={download ? 'storage-download-stop' : undefined}
    aria-label={download ? `Stop download of ${job.model_id} on ${job.target_node_name}` : `Cancel ${job.model_id} ${job.kind ?? 'transfer'}`}
    title={!blocked ? (download ? 'Stop downloading and keep cached files for resuming later.' : undefined) : selective ? 'Selective downloads cannot be stopped mid-flight; cached files are kept for resuming.' : 'Update this node agent to stop a running download safely.'}
    disabled={busy || stopping || blocked}
    onClick={onCancel}
  >{iconOnly ? <Square size={13} aria-hidden="true" /> : label}</Button>
}

function ManageDrivesModal({
  node,
  onClose,
  onChanged,
}: {
  node: StorageNode
  onClose: () => void
  onChanged: () => void
}) {
  const [data, setData] = useState<StorageNodeDisksResponse>()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string>()
  const [busy, setBusy] = useState<string>()
  const [label, setLabel] = useState('')
  const [path, setPath] = useState('')

  const load = async () => {
    setLoading(true)
    setError(undefined)
    try {
      const response = await api.storage.disks(node.id)
      setData(response)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not inspect drives on this node')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void load()
  }, [node.id])

  const addDrive = async (driveLabel: string, drivePath: string, key: string) => {
    setBusy(key)
    setError(undefined)
    try {
      await api.storage.addDrive(node.id, { label: driveLabel.trim(), path: drivePath.trim() })
      setLabel('')
      setPath('')
      await load()
      onChanged()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not add storage drive')
    } finally {
      setBusy(undefined)
    }
  }

  const removeDrive = async (driveId: string) => {
    setBusy(`remove:${driveId}`)
    setError(undefined)
    try {
      await api.storage.removeDrive(node.id, driveId)
      await load()
      onChanged()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not remove storage drive')
    } finally {
      setBusy(undefined)
    }
  }

  const submitCustom = (event: FormEvent) => {
    event.preventDefault()
    if (!label.trim() || !path.trim()) return
    void addDrive(label, path, 'custom')
  }

  const addDetected = (disk: StorageDiskCandidate) => {
    void addDrive(disk.label, disk.suggested_cache_path, `disk:${disk.mountpoint}`)
  }

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={(event) => event.target === event.currentTarget && !busy && onClose()}>
      <section className="modal storage-drives-modal" role="dialog" aria-modal="true" aria-labelledby="manage-drives-title">
        <div className="modal-heading">
          <div>
            <p className="eyebrow">Node storage drives</p>
            <h2 id="manage-drives-title">Manage drives on {node.name}</h2>
          </div>
          <button type="button" className="icon-button" disabled={Boolean(busy)} onClick={onClose} aria-label="Close drive manager"><X size={16} /></button>
        </div>
        <p className="modal-description">Register additional mounted disks as Hugging Face model caches on this machine. Removing a drive unregisters it from SparkDeck without deleting weights on disk.</p>
        {error && <p className="form-error" role="alert">{error}</p>}
        {loading && !data && <LoadingState label="Inspecting mounted disks" />}
        {data && <>
          <div className="storage-drives-section">
            <h3>Configured drives</h3>
            <ul className="storage-configured-drives">
              {data.drives.map((drive) => (
                <li key={drive.id}>
                  <div>
                    <strong>{drive.label}{drive.is_primary ? ' (Primary)' : ''}</strong>
                    <small>{drive.path}{drive.free_size != null ? ` · ${formatBytes(drive.free_size)} free` : ''}{drive.total_size != null ? ` / ${formatBytes(drive.total_size)}` : ''}</small>
                  </div>
                  {!drive.is_primary && (
                    <Button
                      variant="tertiary"
                      disabled={Boolean(busy)}
                      aria-label={`Remove drive ${drive.label}`}
                      onClick={() => void removeDrive(drive.id)}
                    >
                      <Trash2 size={14} /> Remove
                    </Button>
                  )}
                </li>
              ))}
            </ul>
          </div>

          {data.disks.length > 0 && (
            <div className="storage-drives-section">
              <h3>Detected mounted disks</h3>
              <ul className="storage-detected-disks">
                {data.disks.map((disk) => {
                  const configured = disk.configured_drive_ids.length > 0
                  return (
                    <li key={disk.mountpoint}>
                      <div>
                        <strong>{disk.label}</strong>
                        <small>{disk.mountpoint} ({disk.fstype}) · {formatBytes(disk.free_bytes)} free of {formatBytes(disk.total_bytes)}</small>
                        <small className="muted">Cache folder: {disk.suggested_cache_path}</small>
                      </div>
                      {configured
                        ? <Status status="running">Configured</Status>
                        : <Button
                            variant="secondary"
                            disabled={Boolean(busy)}
                            onClick={() => addDetected(disk)}
                          >
                            <Plus size={14} /> {busy === `disk:${disk.mountpoint}` ? 'Adding…' : 'Add disk'}
                          </Button>}
                    </li>
                  )
                })}
              </ul>
            </div>
          )}

          <form className="storage-custom-drive-form" onSubmit={submitCustom}>
            <h3>Add custom cache path</h3>
            <div className="field-grid">
              <label className="field">
                <span>Drive label</span>
                <input
                  type="text"
                  value={label}
                  onChange={(event) => setLabel(event.target.value)}
                  placeholder="e.g. NVMe 2"
                  disabled={Boolean(busy)}
                />
              </label>
              <label className="field">
                <span>Cache directory path</span>
                <input
                  type="text"
                  value={path}
                  onChange={(event) => setPath(event.target.value)}
                  placeholder="e.g. /mnt/nvme2/sparkdeck-hf-cache"
                  disabled={Boolean(busy)}
                />
              </label>
            </div>
            <div className="modal-actions">
              <Button type="button" disabled={Boolean(busy)} onClick={onClose}>Done</Button>
              <Button type="submit" variant="primary" disabled={Boolean(busy) || !label.trim() || !path.trim()}>
                <Plus size={14} /> {busy === 'custom' ? 'Adding…' : 'Add drive'}
              </Button>
            </div>
          </form>
        </>}
      </section>
    </div>
  )
}

export function StoragePage() {
  const { confirm, confirmationDialog } = useConfirmDialog()
  const resource = useResource((signal) => api.storage.get(signal))
  const [sourceEndpointKey, setSourceEndpointKey] = useState('')
  const [modelId, setModelId] = useState('')
  const [targetEndpointKeys, setTargetEndpointKeys] = useState<string[]>([])
  const [transferMode, setTransferMode] = useState<'copy' | 'move'>('copy')
  const [dragMode, setDragMode] = useState<'copy' | 'move'>('copy')
  const [pullModelId, setPullModelId] = useState('')
  const [pullRevision, setPullRevision] = useState('main')
  const [pullNodeId, setPullNodeId] = useState('')
  const [pullDriveId, setPullDriveId] = useState(DEFAULT_DRIVE_ID)
  const [manageDrivesNode, setManageDrivesNode] = useState<StorageNode>()
  const [busy, setBusy] = useState<string>()
  const [error, setError] = useState<string>()
  const [notice, setNotice] = useState<string>()
  const [queuedJobs, setQueuedJobs] = useState<StorageTransferJob[]>([])
  const [stoppingDownloads, setStoppingDownloads] = useState<Set<string>>(new Set())
  const [stopRequests, setStopRequests] = useState<Set<string>>(new Set())
  const [modelSearch, setModelSearch] = useState('')
  const [draggedModel, setDraggedModel] = useState<DraggedModel>()
  const [dropTargetKey, setDropTargetKey] = useState<string>()
  const [shiftDrag, setShiftDrag] = useState(false)
  const draggedModelRef = useRef<DraggedModel | undefined>(undefined)

  const nodes = useMemo(() => (resource.data?.nodes ?? []).map((node) => ({
    ...node,
    models: [...node.models].sort(compareModels),
    drives: node.drives?.map((drive) => ({
      ...drive,
      models: [...drive.models].sort(compareModels),
    })),
  })), [resource.data?.nodes])

  const visibleNodes = useMemo(
    () => nodes.filter((node) => node.hidden_from_dashboard !== true),
    [nodes],
  )

  const endpoints = useMemo<TransferEndpoint[]>(() => {
    const items: TransferEndpoint[] = []
    for (const node of visibleNodes) {
      const drives = nodeDrives(node)
      const multiDrive = drives.length > 1
      for (const drive of drives) {
        items.push({
          key: endpointKey(node.id, drive.id),
          nodeId: node.id,
          nodeName: node.name,
          driveId: drive.id,
          driveLabel: drive.label,
          isPrimary: drive.is_primary ?? drive.id === DEFAULT_DRIVE_ID,
          multiDrive,
          online: node.online,
          models: drive.models,
          freeSize: drive.free_size,
          totalSize: drive.total_size,
        })
      }
    }
    return items
  }, [visibleNodes])

  const endpointByKey = useMemo(
    () => new Map(endpoints.map((ep) => [ep.key, ep])),
    [endpoints],
  )

  const sourceEndpoint = endpointByKey.get(sourceEndpointKey)
  const sourceModels = sourceEndpoint?.models.filter(isTransferableModel) ?? []
  const hasAnyMultiDriveNode = visibleNodes.some((node) => nodeDrives(node).length > 1)

  const inventory = useMemo(() => {
    const models = new Map<string, { model: StorageModel; nodes: Map<string, StorageModel> }>()
    visibleNodes.forEach((node) => node.models.forEach((model) => {
      const current = models.get(model.model_id)
      if (current) {
        current.nodes.set(node.id, model)
        if (current.model.partial && !model.partial) current.model = model
      } else models.set(model.model_id, { model, nodes: new Map([[node.id, model]]) })
    }))
    return [...models.values()].sort((left, right) => compareModels(left.model, right.model))
  }, [visibleNodes])

  const normalizedModelSearch = modelSearch.trim().toLowerCase()
  const matchesModelSearch = (candidateModelId: string) => (
    !normalizedModelSearch || candidateModelId.toLowerCase().includes(normalizedModelSearch)
  )
  const filteredInventory = inventory.filter(({ model }) => matchesModelSearch(model.model_id))

  const transferJobs = useMemo(() => {
    const serverJobs = resource.data?.jobs ?? []
    const knownJobIds = new Set(serverJobs.map((job) => job.id))
    return [...serverJobs, ...queuedJobs.filter((job) => !knownJobIds.has(job.id))]
  }, [queuedJobs, resource.data?.jobs])

  useEffect(() => {
    const terminal = transferJobs.filter((job) => stoppingDownloads.has(job.id) && (!isActive(job) || (job.phase === 'canceling' && Boolean(job.error) && !stopRequests.has(job.id))))
    if (!terminal.length) return
    const canceled = terminal.find((job) => ['canceled', 'cancelled'].includes(job.status.toLowerCase()))
    if (canceled) setNotice(`Stopped download of ${canceled.model_id} on ${canceled.target_node_name}. Cached files are kept; use Finish download to resume.`)
    else setNotice(undefined)
    setStoppingDownloads((current) => new Set([...current].filter((id) => !terminal.some((job) => job.id === id))))
  }, [transferJobs, stoppingDownloads, stopRequests])

  const isStopping = (job: StorageTransferJob) => isActive(job) && ((job.phase === 'canceling' && !job.error) || stoppingDownloads.has(job.id) || stopRequests.has(job.id))
  const visibleNodeIds = useMemo(() => new Set(visibleNodes.map((node) => node.id)), [visibleNodes])
  const visibleTransferJobs = useMemo(
    () => transferJobs.filter((job) =>
      (job.kind === 'download' || !job.source_node_id || visibleNodeIds.has(job.source_node_id))
      && visibleNodeIds.has(job.target_node_id),
    ),
    [transferJobs, visibleNodeIds],
  )
  const visibleRecentJobs = useMemo(() => [...visibleTransferJobs].sort(compareJobsNewestFirst).slice(0, 5), [visibleTransferJobs])

  const activeJobsByEndpoint = useMemo(() => {
    const jobsByEndpoint = new Map<string, Map<string, StorageTransferJob>>()
    const activeJobs = [...visibleTransferJobs].filter(isActive).sort(compareJobsNewestFirst)
    activeJobs.forEach((job) => {
      const key = endpointKey(job.target_node_id, job.target_drive_id || DEFAULT_DRIVE_ID)
      const epJobs = jobsByEndpoint.get(key) ?? new Map<string, StorageTransferJob>()
      if (!epJobs.has(job.model_id)) epJobs.set(job.model_id, job)
      jobsByEndpoint.set(key, epJobs)
    })
    return jobsByEndpoint
  }, [visibleTransferJobs])

  useEffect(() => {
    if (!endpoints.length) return
    const selected = endpoints.find((ep) => ep.key === sourceEndpointKey && ep.online && ep.models.some(isTransferableModel))
      ?? endpoints.find((ep) => ep.online && ep.models.some(isTransferableModel))
    const completeModels = selected?.models.filter(isTransferableModel) ?? []
    const nextSourceKey = selected?.key ?? ''
    const nextModelId = completeModels.some((model) => model.model_id === modelId)
      ? modelId
      : completeModels[0]?.model_id ?? ''
    setSourceEndpointKey(nextSourceKey)
    setModelId(nextModelId)
    setTargetEndpointKeys((current) => current.filter((key) => {
      if (key === nextSourceKey) return false
      const ep = endpointByKey.get(key)
      return Boolean(ep && ep.online && !ep.models.some((model) => model.model_id === nextModelId))
    }))
  }, [modelId, endpoints, endpointByKey, sourceEndpointKey])

  useEffect(() => {
    if (!visibleNodes.length) return
    const currentNode = visibleNodes.find((n) => n.id === pullNodeId && n.online)
      ?? visibleNodes.find((n) => n.online)
    if (currentNode) {
      if (currentNode.id !== pullNodeId) setPullNodeId(currentNode.id)
      const drives = nodeDrives(currentNode)
      if (!drives.some((d) => d.id === pullDriveId)) {
        setPullDriveId(drives[0]?.id ?? DEFAULT_DRIVE_ID)
      }
    }
  }, [visibleNodes, pullNodeId, pullDriveId])

  const hasActiveJobs = Boolean(resource.data?.enabled && visibleTransferJobs.some(isActive))
  useEffect(() => {
    if (!hasActiveJobs || resource.loading) return
    const timer = window.setTimeout(resource.reload, 3000)
    return () => window.clearTimeout(timer)
  }, [hasActiveJobs, resource.loading, resource.reload])

  const enable = async (enabled: boolean) => {
    setBusy('settings')
    setError(undefined)
    setNotice(undefined)
    try {
      await api.storage.setEnabled(enabled)
      setNotice(enabled ? 'Virtual NAS enabled.' : 'Virtual NAS disabled.')
      resource.reload()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not update Virtual NAS')
    } finally {
      setBusy(undefined)
    }
  }

  const queueTransfer = async (
    transferModelId: string,
    source: { nodeId: string; driveId: string },
    targets: Array<{ nodeId: string; driveId: string }>,
    mode: 'copy' | 'move' = 'copy',
  ) => {
    if (!targets.length) return
    setBusy('transfer')
    setError(undefined)
    setNotice(undefined)
    try {
      const usesSecondaryDrive = (
        source.driveId !== DEFAULT_DRIVE_ID
        || targets.some((t) => t.driveId !== DEFAULT_DRIVE_ID)
        || targets.some((t) => t.nodeId === source.nodeId)
      )
      const payload: CreateStorageTransferInput = usesSecondaryDrive
        ? {
            model_id: transferModelId,
            source_node_id: source.nodeId,
            source_drive_id: source.driveId,
            targets: targets.map((t) => ({ node_id: t.nodeId, drive_id: t.driveId })),
            ...(mode === 'move' ? { mode: 'move' } : {}),
          }
        : {
            model_id: transferModelId,
            source_node_id: source.nodeId,
            target_node_ids: targets.map((t) => t.nodeId),
            ...(mode === 'move' ? { mode: 'move' } : {}),
          }
      const result = await api.storage.transfer(payload)
      setQueuedJobs((current) => {
        const currentIds = new Set(current.map((job) => job.id))
        return [...current, ...(result.jobs ?? []).filter((job) => !currentIds.has(job.id))]
      })
      const targetNames = targets.map((t) => {
        const ep = endpointByKey.get(endpointKey(t.nodeId, t.driveId))
        if (!ep) return t.nodeId
        return ep.multiDrive ? `${ep.nodeName} (${ep.driveLabel})` : ep.nodeName
      }).join(', ')
      const isLocal = targets.every((t) => t.nodeId === source.nodeId)
      const verb = mode === 'move' ? 'move' : 'transfer'
      setNotice(`Queued ${transferModelId} for ${isLocal ? 'fast local ' : ''}${verb} to ${targetNames}.`)
      setTargetEndpointKeys([])
      resource.reload()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not queue model transfer')
    } finally {
      setBusy(undefined)
      setDraggedModel(undefined)
      setDropTargetKey(undefined)
      setShiftDrag(false)
      draggedModelRef.current = undefined
    }
  }

  const submitTransfer = (event: FormEvent) => {
    event.preventDefault()
    if (!sourceEndpoint || !sourceEndpoint.models.some((model) => model.model_id === modelId && isTransferableModel(model)) || !targetEndpointKeys.length) return
    const resolvedTargets = targetEndpointKeys
      .map((key) => endpointByKey.get(key))
      .filter((ep): ep is TransferEndpoint => Boolean(ep))
      .map((ep) => ({ nodeId: ep.nodeId, driveId: ep.driveId }))
    if (!resolvedTargets.length) return
    const effectiveMode = resolvedTargets.length === 1 ? transferMode : 'copy'
    void queueTransfer(
      modelId,
      { nodeId: sourceEndpoint.nodeId, driveId: sourceEndpoint.driveId },
      resolvedTargets,
      effectiveMode,
    )
  }

  const submitPullModel = async (event: FormEvent) => {
    event.preventDefault()
    const trimmedModel = pullModelId.trim()
    if (!trimmedModel || !pullNodeId) return
    setBusy('pull')
    setError(undefined)
    setNotice(undefined)
    try {
      const result = await api.storage.pullModel(pullNodeId, trimmedModel, {
        revision: pullRevision.trim() || 'main',
        driveId: pullDriveId || DEFAULT_DRIVE_ID,
      })
      setQueuedJobs((current) => {
        const currentIds = new Set(current.map((job) => job.id))
        return [...current, ...(result.jobs ?? []).filter((job) => !currentIds.has(job.id))]
      })
      const targetNode = visibleNodes.find((n) => n.id === pullNodeId)
      const targetDrives = targetNode ? nodeDrives(targetNode) : []
      const targetDrive = targetDrives.find((d) => d.id === pullDriveId)
      const destText = targetNode
        ? (targetDrives.length > 1 && targetDrive ? `${targetNode.name} (${targetDrive.label})` : targetNode.name)
        : pullNodeId
      setNotice(`Queued Hugging Face download of ${trimmedModel} to ${destText}.`)
      setPullModelId('')
      resource.reload()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not queue model download')
    } finally {
      setBusy(undefined)
    }
  }

  const startDrag = (event: DragEvent, model: StorageModel, node: StorageNode, drive: StorageDrive) => {
    if (!isTransferableModel(model)) return
    const payload: DraggedModel = {
      modelId: model.model_id,
      sourceNodeId: node.id,
      sourceNodeName: node.name,
      sourceDriveId: drive.id,
      sourceDriveLabel: drive.label,
    }
    draggedModelRef.current = payload
    setDraggedModel(payload)
    setShiftDrag(event.shiftKey)
    event.dataTransfer.effectAllowed = 'copyMove'
    event.dataTransfer.setData('text/plain', model.model_id)
  }

  const dropModel = (event: DragEvent, targetNode: StorageNode, targetDrive: StorageDrive) => {
    const payload = draggedModelRef.current
    const sameEndpoint = payload
      && payload.sourceNodeId === targetNode.id
      && payload.sourceDriveId === targetDrive.id
    if (!payload || !targetNode.online || sameEndpoint || targetDrive.models.some((model) => model.model_id === payload.modelId)) return
    event.preventDefault()
    const isSameMachine = payload.sourceNodeId === targetNode.id
    const effectiveMode: 'copy' | 'move' = (isSameMachine && (event.shiftKey || dragMode === 'move'))
      ? 'move'
      : (dragMode === 'move' ? 'move' : 'copy')
    void queueTransfer(
      payload.modelId,
      { nodeId: payload.sourceNodeId, driveId: payload.sourceDriveId },
      [{ nodeId: targetNode.id, driveId: targetDrive.id }],
      effectiveMode,
    )
  }

  const removeModel = async (node: StorageNode, model: StorageModel, drive?: StorageDrive) => {
    if (model.deletable === false) return
    const drives = nodeDrives(node)
    const driveId = drive?.id ?? model.drive_id ?? DEFAULT_DRIVE_ID
    const locationLabel = drives.length > 1 && drive ? `${node.name} (${drive.label})` : node.name
    const plainFiles = model.plain_file_count ?? 0
    if (!await confirm({
      title: `Delete ${model.model_id}?`,
      message: model.externally_managed
        ? `Delete these weights from ${locationLabel}? The files will be deleted from ComfyUI's model folders. Copies on other nodes are not affected.`
        : model.linked_outside_cache && plainFiles === 0
          ? `Delete the cached links to ${model.model_id} on ${locationLabel}? The linked weights stay where they are and keep using that space. Copies on other nodes are not affected.`
          : model.linked_outside_cache
            ? `Delete ${model.model_id} from ${locationLabel}? The ${plainFiles} locally cached file${plainFiles === 1 ? '' : 's'} on this node will be removed as well, while the linked external weights stay where they are. Copies on other nodes are not affected.`
            : `Delete these weights from ${locationLabel}? Copies on other ${drives.length > 1 ? 'drives or ' : ''}nodes are not affected.`,
      confirmLabel: 'Delete weights',
      danger: true,
    })) return
    const busyKey = `delete:${endpointKey(node.id, driveId)}:${model.model_id}`
    setBusy(busyKey)
    setError(undefined)
    setNotice(undefined)
    try {
      await api.storage.removeModel(node.id, model.model_id, driveId)
      setNotice(model.linked_outside_cache
        ? plainFiles === 0
          ? `Deleted the cached links to ${model.model_id} on ${locationLabel}. The linked weights remain in their external folder.`
          : `Deleted ${model.model_id} from ${locationLabel}. Its local cache files were removed; the linked external weights remain in place.`
        : `Deleted ${model.model_id} from ${locationLabel}.`)
      resource.reload()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not delete model weights')
    } finally {
      setBusy(undefined)
    }
  }

  const finishDownload = async (node: StorageNode, model: StorageModel, drive?: StorageDrive) => {
    if (!isPartialModel(model) || !node.online) return
    const drives = nodeDrives(node)
    const driveId = drive?.id ?? model.drive_id ?? DEFAULT_DRIVE_ID
    const locationLabel = drives.length > 1 && drive ? `${node.name} (${drive.label})` : node.name
    if (!await confirm({
      title: `Finish downloading ${model.model_id}?`,
      message: `Resume the Hugging Face download on ${locationLabel}? SparkDeck will reuse the partial cache and remove the warning when the download completes.`,
      confirmLabel: 'Finish download',
    })) return
    const busyKey = `download:${endpointKey(node.id, driveId)}:${model.model_id}`
    setBusy(busyKey)
    setError(undefined)
    setNotice(`Preparing ${model.model_id} on ${locationLabel}...`)
    try {
      const result = await api.storage.finishDownload(node.id, model.model_id, model.revision, driveId)
      setQueuedJobs((current) => {
        const currentIds = new Set(current.map((job) => job.id))
        return [...current, ...(result.jobs ?? []).filter((job) => !currentIds.has(job.id))]
      })
      setNotice(result.resume_in_progress
        ? `${model.model_id} is already downloading on ${locationLabel}; showing its live progress.`
        : result.resumed_files
          ? `Resumed ${model.model_id} on ${locationLabel} for its ${result.resumed_files.length} selected file${result.resumed_files.length === 1 ? '' : 's'}. The transfer queue tracks its progress.`
          : `Queued ${model.model_id} to finish downloading on ${locationLabel}.`)
      resource.reload()
    } catch (reason) {
      setNotice(undefined)
      setError(reason instanceof Error ? reason.message : 'Could not finish model download')
    } finally {
      setBusy(undefined)
    }
  }

  const cancel = async (job: StorageTransferJob) => {
    setBusy(job.id)
    setError(undefined)
    setNotice(undefined)
    const download = job.kind === 'download'
    if (download) {
      setStoppingDownloads((current) => new Set(current).add(job.id))
      setStopRequests((current) => new Set(current).add(job.id))
    }
    try {
      const updated = await api.storage.cancel(job.id)
      if (updated?.id === job.id) resource.setData((current) => current ? { ...current, jobs: current.jobs.some((item) => item.id === updated.id) ? current.jobs.map((item) => item.id === updated.id ? updated : item) : [...current.jobs, updated] } : current)
      if (download && (!updated || (isActive(updated) && !updated.error))) setNotice(`Stopping download of ${job.model_id} on ${job.target_node_name}. Waiting for the node to confirm it stopped; cached files will be kept.`)
      else if (!download) setNotice(`Cancelled transfer of ${job.model_id} to ${job.target_node_name}.`)
      resource.reload()
    } catch (reason) {
      if (download) setStoppingDownloads((current) => { const next = new Set(current); next.delete(job.id); return next })
      setError(reason instanceof Error ? reason.message : download ? 'Could not stop download' : 'Could not cancel transfer')
      resource.reload()
    } finally {
      if (download) setStopRequests((current) => { const next = new Set(current); next.delete(job.id); return next })
      setBusy(undefined)
    }
  }

  const renderDriveContents = (
    node: StorageNode,
    drive: StorageDrive,
    multiDrive: boolean,
  ) => {
    const epKey = endpointKey(node.id, drive.id)
    const activeJobs = new Map(
      [...(activeJobsByEndpoint.get(epKey) ?? new Map<string, StorageTransferJob>())]
        .filter(([activeModelId]) => matchesModelSearch(activeModelId)),
    )
    const modelsById = new Map(drive.models.map((model) => [model.model_id, model]))
    const weightRows = [
      ...[...activeJobs.values()].sort(compareJobsNewestFirst).map((job) => job.model_id),
      ...drive.models.filter((model) => matchesModelSearch(model.model_id) && !activeJobs.has(model.model_id)).sort(compareModels).map((model) => model.model_id),
    ]
    const used = drive.models.reduce(
      (total, model) => total + modelCapacityBytes(model),
      0,
    )
    const cacheFree = node.online && typeof drive.free_size === 'number' ? drive.free_size : undefined
    const hasFree = cacheFree !== undefined
    const capacity = hasFree ? used + cacheFree : (drive.total_size ?? 0)
    const alreadyStored = Boolean(draggedModel && drive.models.some((model) => model.model_id === draggedModel.modelId))
    const sameEndpoint = Boolean(draggedModel && draggedModel.sourceNodeId === node.id && draggedModel.sourceDriveId === drive.id)
    const validDrop = Boolean(draggedModel && node.online && !sameEndpoint && !alreadyStored)
    const isSameMachineDrop = Boolean(draggedModel && draggedModel.sourceNodeId === node.id && draggedModel.sourceDriveId !== drive.id)
    const activeDragMode = (isSameMachineDrop && shiftDrag) || dragMode === 'move' ? 'move' : 'copy'

    const dropHintText = dropTargetKey === epKey
      ? `Drop to ${activeDragMode} ${draggedModel?.modelId}${isSameMachineDrop ? ' (fast local)' : ''}`
      : alreadyStored
        ? 'This model is already available here'
        : !node.online
          ? 'Node must be online to receive transfers'
          : isSameMachineDrop && validDrop
            ? `Drop here for fast local ${activeDragMode} (hold Shift to move)`
            : 'Drop model weights here to queue a copy'

    const body = <>
      <div className="storage-capacity">
        <span>{formatBytes(used)} used</span>
        {hasFree && <span>{formatBytes(cacheFree)} free</span>}
        <span>{formatBytes(capacity)} total</span>
      </div>
      <div className="storage-capacity-track" aria-label={multiDrive ? `${node.name} ${drive.label} used model storage` : `${node.name} used model storage`}><span style={{ width: `${capacity > 0 ? Math.min(100, (used / capacity) * 100) : 0}%` }} /></div>
      <p className="storage-drop-hint">{dropHintText}</p>
      {weightRows.length === 0 ? <p className="storage-node-empty">{normalizedModelSearch ? 'No models match this search' : 'No model weights reported'}</p> : <ul className="storage-weight-list">
        {weightRows.map((rowModelId) => {
          const job = activeJobs.get(rowModelId)
          const model = modelsById.get(rowModelId)
          const locationName = multiDrive ? `${node.name} (${drive.label})` : node.name
          if (!job && model) return <li
            key={`${epKey}:${model.model_id}`}
            draggable={node.online && isTransferableModel(model)}
            aria-label={model.partial
              ? `Partial cache ${model.model_id} on ${locationName}`
              : model.externally_managed
                ? `Installed weights ${model.model_id} on ${locationName}`
                : `Transfer ${model.model_id} from ${locationName}`}
            onDragStart={(event) => startDrag(event, model, node, drive)}
            onDragEnd={() => {
              draggedModelRef.current = undefined
              setDraggedModel(undefined)
              setDropTargetKey(undefined)
              setShiftDrag(false)
            }}
          >
            {isPartialModel(model) ? <button
              type="button"
              className="storage-partial-action"
              aria-label={`Finish download of ${model.model_id} on ${locationName}`}
              title={`Finish download on ${locationName}`}
              disabled={!node.online || busy === `download:${epKey}:${model.model_id}` || busy === `delete:${epKey}:${model.model_id}`}
              onClick={() => void finishDownload(node, model, drive)}
            ><AlertTriangle className="storage-partial-icon" size={15} aria-hidden="true" /></button> : <GripVertical size={15} aria-hidden="true" />}
            <div><strong title={model.model_id}>{model.model_id}</strong><small>{modelSizeText(model)}{model.quantizations?.length ? ` · ${model.quantizations.join(', ')}` : ''}{model.revision && !model.externally_managed ? ` · ${model.revision}` : ''}{model.partial ? ' · Partial' : ''}{modelLinkNotice(model)}</small></div>
            {model.deletable !== false && <Button
              variant="tertiary"
              aria-label={`Delete ${model.model_id} from ${locationName}`}
              title={`Delete from ${locationName}`}
              disabled={!node.online || busy === `delete:${epKey}:${model.model_id}` || busy === `download:${epKey}:${model.model_id}`}
              onClick={() => void removeModel(node, model, drive)}
            ><Trash2 size={15} /></Button>}
          </li>
          if (!job) return null
          const progress = jobProgress(job)
          const downloading = job.kind === 'download'
          const running = job.status.toLowerCase() === 'running'
          const finalizing = isFinalizing(job)
          const stopping = isStopping(job)
          const activity = job.phase === 'canceling' && job.error && !stopping
            ? 'Stop not confirmed'
            : stopping
              ? downloading ? 'Stopping download' : 'Stopping transfer'
              : finalizing
                ? `Finalizing on ${locationName}`
                : downloading
                  ? running ? 'Downloading from Hugging Face' : 'Download queued'
                  : job.is_local_transfer
                    ? running ? `${job.transfer_mode === 'move' ? 'Moving' : 'Copying'} from ${job.source_drive_label || 'Primary'} (fast local)` : 'Local transfer queued'
                    : running ? `Transferring from ${job.source_node_name}` : 'Transfer queued'
          const phaseLabel = finalizationLabel(job)
          return <li
            className="storage-active-weight"
            key={`job:${job.id}`}
            aria-label={`${activity} ${job.model_id} on ${locationName}`}
            style={{ '--storage-active-progress': `${progress}%` } as CSSProperties}
          >
            {downloading ? <DownloadCloud size={15} aria-hidden="true" /> : <ArrowLeftRight size={15} aria-hidden="true" />}
            <div><strong>{job.model_id}</strong><small>{activity}{job.bytes_total > 0 ? ` · ${formatBytes(job.bytes_total)}` : ''}</small><SmoothProgress value={progress} label={`${activity} ${job.model_id} progress`} /><small>{formatProgress(progress)}% · {formatBytes(job.bytes_transferred)} of {formatBytes(job.bytes_total)}{transferRateText(job)}</small>{downloading && <small>{running && !stopping && (isSelectiveDownload(job) ? 'Non-stop; resumes from cached files' : job.download_cancelable !== true ? 'Update node agent to stop' : 'Stop keeps cached files')}</small>}{job.error && <small role="alert" title={job.error}>{job.error}</small>}{finalizing && <><small className="storage-finalization-label">{phaseLabel}</small><FinalizationProgress label={phaseLabel} /></>}</div>
            <JobCancelButton job={job} stopping={isStopping(job)} busy={busy === job.id} onCancel={() => void cancel(job)} />
          </li>
        })}
      </ul>}
    </>

    return {
      epKey,
      validDrop,
      body,
      onDragEnter: (event: DragEvent) => {
        if (!validDrop) return
        event.preventDefault()
        setShiftDrag(event.shiftKey)
        setDropTargetKey(epKey)
      },
      onDragOver: (event: DragEvent) => {
        if (!validDrop) return
        event.preventDefault()
        setShiftDrag(event.shiftKey)
        event.dataTransfer.dropEffect = (event.shiftKey || dragMode === 'move') ? 'move' : 'copy'
      },
      onDragLeave: (event: DragEvent) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDropTargetKey(undefined)
      },
      onDrop: (event: DragEvent) => dropModel(event, node, drive),
    }
  }

  const pullNode = visibleNodes.find((n) => n.id === pullNodeId)
  const pullDrives = pullNode ? nodeDrives(pullNode) : []
  const targetCandidates = endpoints.filter((ep) => ep.key !== sourceEndpointKey)

  return (
    <div className="page storage-page">
      <PageHeader
        eyebrow="Cluster model weights"
        title="Storage"
        description="Treat model weights across your SparkDeck nodes and drives as one managed inventory, without exposing host file paths."
        actions={resource.data?.enabled ? <>
          <Button onClick={resource.reload}><RefreshCw size={15} /> Refresh</Button>
          <Button onClick={() => void enable(false)} disabled={busy === 'settings'}>Disable Virtual NAS</Button>
        </> : undefined}
      />

      {resource.loading && !resource.data && <LoadingState label="Loading Virtual NAS" />}
      {resource.error && !resource.data && <ErrorState message={resource.error} onRetry={resource.reload} />}
      {error && <p className="inline-error" role="alert">{error}</p>}
      {notice && <p className="inline-success" role="status">{notice}</p>}

      {resource.data && !resource.data.enabled && <Panel className="storage-disabled">
        <span className="storage-feature-icon"><Database size={20} /></span>
        <div><h2>Virtual NAS is off</h2><p>Enable it to inventory model weights by node and drive and queue copies between online systems. SparkDeck reports model identity and size only, never filesystem paths.</p></div>
        <Button variant="primary" onClick={() => void enable(true)} disabled={busy === 'settings'}>{busy === 'settings' ? 'Enabling…' : 'Enable Virtual NAS'}</Button>
      </Panel>}

      {resource.data?.enabled && <>
        <div className="section-heading"><div><h2>Node storage</h2><p>Drag a model to another drive on the same machine for fast local transfer, or to another online node.</p></div></div>
        <div className="storage-toolbar">
          <label className="storage-model-search">
            <span className="sr-only">Search models across all storage nodes</span>
            <Search size={16} aria-hidden="true" />
            <input
              type="search"
              value={modelSearch}
              onChange={(event) => setModelSearch(event.target.value)}
              placeholder="Search models across all nodes"
            />
          </label>
          {hasAnyMultiDriveNode && (
            <div className="storage-mode-toggle" role="group" aria-label="Drag and drop transfer mode">
              <button
                type="button"
                className={dragMode === 'copy' ? 'active' : undefined}
                aria-pressed={dragMode === 'copy'}
                onClick={() => setDragMode('copy')}
              >Copy</button>
              <button
                type="button"
                className={dragMode === 'move' ? 'active' : undefined}
                aria-pressed={dragMode === 'move'}
                onClick={() => setDragMode('move')}
              >Move</button>
            </div>
          )}
        </div>
        {visibleNodes.length === 0 ? <EmptyState title="No storage nodes" description="Join a node to the cluster before transferring model weights." /> : <div className="storage-node-grid">
          {visibleNodes.map((node) => {
            const drives = nodeDrives(node)
            const multiDrive = drives.length > 1
            if (!multiDrive) {
              const single = renderDriveContents(node, drives[0], false)
              return <Panel
                className={`storage-node-panel ${single.validDrop ? 'drop-target' : ''} ${dropTargetKey === single.epKey ? 'drop-active' : ''}`}
                key={node.id}
                aria-label={`Storage on ${node.name}`}
                onDragEnter={single.onDragEnter}
                onDragOver={single.onDragOver}
                onDragLeave={single.onDragLeave}
                onDrop={single.onDrop}
              >
                <div className="storage-node-heading">
                  <HardDrive size={18} />
                  <div>
                    <h3 title={node.name}>{node.name}</h3>
                    <Status status={node.online ? 'running' : 'offline'}>{node.online ? 'Online' : 'Offline'}</Status>
                  </div>
                  {node.online && node.multi_drive_capable !== false && (
                    <Button
                      variant="tertiary"
                      className="storage-manage-drives-btn"
                      aria-label={`Manage drives on ${node.name}`}
                      onClick={() => setManageDrivesNode(node)}
                    >
                      <Plus size={13} /> Drives
                    </Button>
                  )}
                </div>
                {single.body}
              </Panel>
            }

            return <Panel
              className="storage-node-panel storage-node-panel-multi"
              key={node.id}
              aria-label={`Storage on ${node.name}`}
            >
              <div className="storage-node-heading">
                <HardDrive size={18} />
                <div>
                  <h3 title={node.name}>{node.name}</h3>
                  <Status status={node.online ? 'running' : 'offline'}>{node.online ? `Online · ${drives.length} drives` : 'Offline'}</Status>
                </div>
                {node.online && node.multi_drive_capable !== false && (
                  <Button
                    variant="tertiary"
                    className="storage-manage-drives-btn"
                    aria-label={`Manage drives on ${node.name}`}
                    onClick={() => setManageDrivesNode(node)}
                  >
                    <Plus size={13} /> Drives
                  </Button>
                )}
              </div>
              <div className="storage-drive-list">
                {drives.map((drive) => {
                  const rendered = renderDriveContents(node, drive, true)
                  return <section
                    key={rendered.epKey}
                    className={`storage-drive-card ${rendered.validDrop ? 'drop-target' : ''} ${dropTargetKey === rendered.epKey ? 'drop-active' : ''}`}
                    aria-label={`Storage on ${node.name} — ${drive.label}`}
                    onDragEnter={rendered.onDragEnter}
                    onDragOver={rendered.onDragOver}
                    onDragLeave={rendered.onDragLeave}
                    onDrop={rendered.onDrop}
                  >
                    <div className="storage-drive-heading">
                      <HardDrive size={14} aria-hidden="true" />
                      <strong>{drive.label}</strong>
                      {drive.is_primary && <span className="storage-drive-badge">Primary</span>}
                    </div>
                    {rendered.body}
                  </section>
                })}
              </div>
            </Panel>
          })}
        </div>}

        <Panel className="storage-transfer-panel">
          <div><h2>Queue a transfer</h2><p>This form is the keyboard and touch-friendly alternative to drag and drop. Choose one source and one or more online targets (including another drive on the same machine).</p></div>
          <form onSubmit={submitTransfer} aria-label="Queue model transfer">
            <div className="field-grid">
              <label className="field"><span>Source node</span><select value={sourceEndpointKey} onChange={(event) => {
                const next = endpointByKey.get(event.target.value)
                setSourceEndpointKey(event.target.value)
                setModelId(next?.models.find(isTransferableModel)?.model_id ?? '')
                setTargetEndpointKeys((current) => current.filter((key) => key !== event.target.value))
              }}><option value="">Select a source</option>{endpoints.map((ep) => {
                const completeCount = ep.models.filter(isTransferableModel).length
                const label = ep.multiDrive ? `${ep.nodeName} — ${ep.driveLabel}` : ep.nodeName
                return <option key={ep.key} value={ep.key} disabled={!ep.online || completeCount === 0}>{label}{!ep.online ? ' (offline)' : completeCount === 0 ? ' (no transferable models)' : ''}</option>
              })}</select></label>
              <label className="field"><span>Model weights</span><select value={modelId} onChange={(event) => {
                const nextModelId = event.target.value
                setModelId(nextModelId)
                setTargetEndpointKeys((current) => current.filter((key) => !endpointByKey.get(key)?.models.some((model) => model.model_id === nextModelId)))
              }} disabled={!sourceEndpoint}><option value="">Select a model</option>{sourceModels.map((model) => <option key={model.model_id} value={model.model_id}>{model.model_id}</option>)}</select></label>
            </div>
            <fieldset className="storage-targets"><legend>Target {hasAnyMultiDriveNode ? 'drives & nodes' : 'nodes'}</legend><p>Select every online destination that should receive {transferMode === 'move' && targetEndpointKeys.length <= 1 ? 'the model' : 'a copy'}.</p><div>
              {targetCandidates.map((ep) => {
                const alreadyAvailable = Boolean(modelId && ep.models.some((model) => model.model_id === modelId))
                const sameMachine = Boolean(sourceEndpoint && ep.nodeId === sourceEndpoint.nodeId)
                const unavailable = !ep.online || alreadyAvailable
                const displayName = ep.multiDrive ? `${ep.nodeName} — ${ep.driveLabel}` : ep.nodeName
                return <label className={`check-field ${unavailable ? 'unavailable' : ''}`} key={ep.key}>
                  <input
                    type="checkbox"
                    checked={targetEndpointKeys.includes(ep.key)}
                    disabled={unavailable || busy === 'transfer'}
                    onChange={(event) => setTargetEndpointKeys((current) => event.target.checked ? [...current, ep.key] : current.filter((key) => key !== ep.key))}
                  />
                  <span>
                    <strong>{displayName}</strong>
                    <small>{!ep.online ? 'Offline' : alreadyAvailable ? 'Model already available' : sameMachine ? `Fast local · ${ep.freeSize != null ? `${formatBytes(ep.freeSize)} free` : `${ep.models.length} models`}` : `${ep.models.length} models available`}</small>
                  </span>
                </label>
              })}
              {targetCandidates.length === 0 && <p className="storage-target-empty">{hasAnyMultiDriveNode ? 'No other nodes or drives are available.' : 'No other nodes are available.'}</p>}
            </div></fieldset>
            {hasAnyMultiDriveNode && (
              <div className="storage-transfer-mode-row">
                <label className="field">
                  <span>Transfer mode</span>
                  <select
                    value={targetEndpointKeys.length > 1 ? 'copy' : transferMode}
                    disabled={targetEndpointKeys.length > 1 || busy === 'transfer'}
                    onChange={(event) => setTransferMode(event.target.value === 'move' ? 'move' : 'copy')}
                  >
                    <option value="copy">Copy (keep source weights)</option>
                    <option value="move">Move (delete source after verified copy)</option>
                  </select>
                </label>
              </div>
            )}
            <div className="storage-transfer-actions"><span>{targetEndpointKeys.length ? `${targetEndpointKeys.length} target${targetEndpointKeys.length === 1 ? '' : 's'} selected` : 'Select at least one target'}</span><Button type="submit" variant="primary" disabled={busy === 'transfer' || !modelId || !sourceEndpointKey || targetEndpointKeys.length === 0}><ArrowLeftRight size={16} /> {busy === 'transfer' ? 'Queueing…' : transferMode === 'move' && targetEndpointKeys.length === 1 ? 'Queue move' : 'Queue transfer'}</Button></div>
          </form>
        </Panel>

        <Panel className="storage-transfer-panel storage-pull-panel">
          <div><h2>Pull weights from Hugging Face</h2><p>Download a Hugging Face model repository directly onto a chosen machine and hard drive.</p></div>
          <form onSubmit={(event) => void submitPullModel(event)} aria-label="Pull model weights to drive">
            <div className="field-grid">
              <label className="field">
                <span>Hugging Face model ID</span>
                <input
                  type="text"
                  value={pullModelId}
                  onChange={(event) => setPullModelId(event.target.value)}
                  placeholder="owner/repository"
                  disabled={busy === 'pull'}
                />
              </label>
              <label className="field">
                <span>Revision</span>
                <input
                  type="text"
                  value={pullRevision}
                  onChange={(event) => setPullRevision(event.target.value)}
                  placeholder="main"
                  disabled={busy === 'pull'}
                />
              </label>
              <label className="field">
                <span>Target node</span>
                <select
                  value={pullNodeId}
                  onChange={(event) => {
                    const nextNodeId = event.target.value
                    setPullNodeId(nextNodeId)
                    const nextNode = visibleNodes.find((n) => n.id === nextNodeId)
                    setPullDriveId(nextNode ? nodeDrives(nextNode)[0]?.id ?? DEFAULT_DRIVE_ID : DEFAULT_DRIVE_ID)
                  }}
                  disabled={busy === 'pull'}
                >
                  <option value="">Select a node</option>
                  {visibleNodes.map((node) => (
                    <option key={node.id} value={node.id} disabled={!node.online}>
                      {node.name}{!node.online ? ' (offline)' : ''}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Target drive</span>
                <select
                  value={pullDriveId}
                  onChange={(event) => setPullDriveId(event.target.value)}
                  disabled={busy === 'pull' || !pullNode}
                >
                  {pullDrives.map((drive) => (
                    <option key={drive.id} value={drive.id}>
                      {drive.label}{drive.free_size != null ? ` (${formatBytes(drive.free_size)} free)` : ''}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="storage-transfer-actions">
              <span>Weights will download directly into the selected drive&apos;s Hugging Face cache.</span>
              <Button type="submit" variant="primary" disabled={busy === 'pull' || !pullModelId.trim() || !pullNodeId}>
                <DownloadCloud size={16} /> {busy === 'pull' ? 'Queueing…' : 'Pull weights'}
              </Button>
            </div>
          </form>
        </Panel>

        <div className="section-heading"><div><h2>Transfer queue</h2><p>Queued, active, completed, and failed model copies.</p></div></div>
        {visibleTransferJobs.length === 0 ? <EmptyState title="No transfers yet" description="Drag a model between drives or node cards, or use the transfer form to queue a copy." /> : <Panel className="table-panel">
          <div className="responsive-table storage-job-table" role="table" aria-label="Model transfer queue">
            <div className="table-row table-header" role="row"><span role="columnheader">Model</span><span role="columnheader">Route</span><span role="columnheader">Status</span><span role="columnheader">Progress</span><span role="columnheader">Actions</span></div>
            {visibleRecentJobs.map((job) => {
              const progress = jobProgress(job)
              const finalizing = isFinalizing(job)
              const phaseLabel = finalizationLabel(job)
              const showSourceDrive = Boolean(job.kind !== 'download' && (job.is_local_transfer || (job.source_drive_id && job.source_drive_id !== DEFAULT_DRIVE_ID)))
              const showTargetDrive = Boolean(job.is_local_transfer || (job.target_drive_id && job.target_drive_id !== DEFAULT_DRIVE_ID))
              const sourceDisplay = showSourceDrive
                ? `${job.source_node_name} (${job.source_drive_label || job.source_drive_id})`
                : job.source_node_name
              const targetDisplay = showTargetDrive
                ? `${job.target_node_name} (${job.target_drive_label || job.target_drive_id})`
                : job.target_node_name
              return <div className="table-row" role="row" key={job.id}>
                <div role="cell" data-label="Model"><strong>{job.model_id}</strong><small>Created {formatTimestamp(job.created_at)}{job.is_local_transfer ? ` · Fast local ${job.transfer_mode === 'move' ? 'move' : 'copy'}` : job.transfer_mode === 'move' ? ' · Move' : ''}</small></div>
                <div role="cell" data-label="Route" className="storage-route"><span>{sourceDisplay}</span><ArrowRight size={13} aria-label="to" /><span>{targetDisplay}</span></div>
                <div role="cell" data-label="Status"><Status status={isStopping(job) ? 'waiting' : job.status}>{isStopping(job) ? 'Stopping...' : isActive(job) && job.phase === 'canceling' && job.error ? 'Stop not confirmed' : job.status}</Status>{job.kind === 'download' && ['canceled', 'cancelled'].includes(job.status.toLowerCase()) && <small>Cached files kept. Finish download to resume.</small>}{job.error && <small className="storage-job-error" role="alert" title={job.error}>{job.error}</small>}</div>
                <div role="cell" data-label="Progress" className="storage-job-progress"><SmoothProgress value={progress} label={`Transfer ${job.model_id} progress`} /><span>{formatProgress(progress)}% · {formatBytes(job.bytes_transferred)} of {formatBytes(job.bytes_total)}{transferRateText(job)}</span>{finalizing && <><span className="storage-finalization-label">{phaseLabel}</span><FinalizationProgress label={phaseLabel} /></>}</div>
                <div role="cell" data-label="Actions" className="row-actions"><JobCancelButton job={job} stopping={isStopping(job)} busy={busy === job.id} onCancel={() => void cancel(job)} /></div>
              </div>
            })}
          </div>
        </Panel>}

        <div className="section-heading"><div><h2>Model inventory</h2><p>Availability matrix across every storage node.</p></div></div>
        {filteredInventory.length === 0 ? <EmptyState title={normalizedModelSearch ? 'No matching models' : 'No model weights found'} description={normalizedModelSearch ? 'Try another model name or clear the search.' : 'Models downloaded on participating nodes will appear here.'} /> : <Panel className="table-panel">
          <div className="responsive-table storage-model-table" role="table" aria-label="Model storage inventory">
            <div className="table-row table-header" role="row"><span role="columnheader">Model</span><span role="columnheader">Size</span><span role="columnheader">Files</span><span role="columnheader">Node availability</span></div>
            {filteredInventory.map(({ model, nodes: locations }) => <div className="table-row" role="row" key={model.model_id}>
              <div role="cell" data-label="Model"><strong title={model.model_id}>{model.model_id}</strong><small>{model.partial ? 'Partial cache' : model.externally_managed ? 'Installed' : model.revision ?? 'Default revision'} · {formatTimestamp(model.last_modified)}</small></div>
              <div role="cell" data-label="Size">{modelSizeText(model)}{modelLinkNotice(model)}</div>
              <div role="cell" data-label="Files">{model.file_count ?? 'Not reported'}</div>
              <div role="cell" data-label="Node availability" className="storage-availability" aria-label={`Model availability for ${model.model_id}`}>{visibleNodes.map((node) => {
                const location = locations.get(node.id)
                const resumable = Boolean(location && isPartialModel(location))
                return <span key={node.id} className={resumable ? 'partial' : location ? 'available' : ''}>{resumable && location ? <button
                  type="button"
                  className="storage-availability-action"
                  aria-label={`Finish download of ${location.model_id} on ${node.name} from inventory`}
                  title={`Finish download on ${node.name}`}
                  disabled={!node.online || busy === `download:${endpointKey(node.id, location.drive_id || DEFAULT_DRIVE_ID)}:${location.model_id}` || busy === `delete:${endpointKey(node.id, location.drive_id || DEFAULT_DRIVE_ID)}:${location.model_id}`}
                  onClick={() => void finishDownload(node, location)}
                >!</button> : <span aria-hidden="true">{location ? '✓' : '—'}</span>} {node.name}</span>
              })}</div>
            </div>)}
          </div>
        </Panel>}
      </>}

      {resource.data && <Panel className="storage-guidance"><h2>How Virtual NAS works</h2><ol>{resource.data.instructions.length ? resource.data.instructions.map((instruction) => <li key={instruction}>{instruction}</li>) : <><li>Keep source and target nodes online while a transfer is active.</li><li>SparkDeck copies model weights between nodes or locally between drives and tracks progress in this queue.</li><li>Deleting a drive copy does not remove the same model from other drives or nodes.</li></>}</ol></Panel>}
      {manageDrivesNode && (
        <ManageDrivesModal
          node={manageDrivesNode}
          onClose={() => setManageDrivesNode(undefined)}
          onChanged={resource.reload}
        />
      )}
      {confirmationDialog}
    </div>
  )
}
