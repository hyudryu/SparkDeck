import type {
  AppSettings,
  BenchmarkAggregate,
  BenchmarkHardware,
  CommunityAggregatesResponse,
  BenchmarkSample,
  BenchmarkModelDetail,
  BenchmarkModelSummary,
  CatalogResponse,
  ChatCompletionResponse,
  ChatMessage,
  ChatResponseMetrics,
  ChatStreamResult,
  ChatStreamUpdate,
  ChatUsage,
  ContainerImage,
  PatchBuild,
  CreatePatchBuildInput,
  CreateDeploymentInput,
  Deployment,
  DeploymentDetail,
  DeploymentLogsResponse,
  DeploymentLaunchControls,
  DeploymentSettingsEnv,
  DeploymentUpdateInput,
  EnvFileDeploymentUpdateInput,
  SystemStats,
  AdmissionStats,
  LogEntry,
  LiveHistorySnapshot,
  SyncStatus,
  CommunityClusterSync,
  CommunityPairResponse,
  CommunityAuthConfig,
  CommunitySession,
  NodeInventoryItem,
  RenameNodeInput,
  ImagePullResult,
  OnboardingStatus,
  JoinClusterInput,
  ControllerTransferPreflight,
  ControllerTransferStatus,
  CreateStorageTransferInput,
  StorageNodeDisksResponse,
  StorageState,
  StorageTransferJob,
  StorageTransferPreflight,
  StorageTransferResult,
  RecipePreparationPlan,
  RecipePreparationResult,
  SavedDeploymentUpdateInput,
  ModelCacheState,
  SavedConfiguration,
  SavedConfigurationDetail,
  RecipeUpdateInput,
  RuntimeFlagsPreview,
  RuntimeFileMount,
  UsageAnalysis,
  UsageSummary,
  InferenceRoutingRule,
  ModelRoutingPolicy,
  ModelRoutingPolicyInput,
  SystemUpdateOverview,
  SystemUpdateJob,
  RouterOSConnectionInput,
  RouterOSNodeOverview,
  RouterOSOverview,
  RouterOSPresence,
  FanControlOverview,
  FanControlMode,
  FanCurveSettings,
  FanHysteresisSettings,
  FanManualSettings,
  FanMaxSpeedResult,
  FanPidSettings,
  FanSettingsUpdateResult,
  GatewayModelList,
  BenchmarkRunnerStatus,
  BenchmarkRunnerModel,
  BenchmarkRunnerRunConfig,
  BenchmarkRunnerRunSummary,
  BenchmarkRunnerRunDetail,
  TemperatureRun,
  TemperatureRunsState,
} from './types'
import type { RuntimeKind } from './types'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly body?: unknown,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

const REQUEST_TIMEOUT_MS = 30_000
// A deployment snapshot includes detailed remote-node status. Those probes are
// individually bounded at 15 seconds, so a 10-second browser deadline could
// abort a healthy request before the controller's own timeout contract ended.
const DEPLOYMENTS_TIMEOUT_MS = 60_000
const DASHBOARD_CORE_TIMEOUT_MS = 10_000
const CONTROLLER_BOOTSTRAP_TIMEOUT_MS = 10_000
// Update readiness has a 100-second backend budget for its complete sequential
// preflight. Let the server return its authoritative blocker/status.
const SYSTEM_UPDATE_OVERVIEW_TIMEOUT_MS = 120_000
// Long-running mutations and non-streaming inference already have
// backend-owned limits. Keep their browser connection alive so the server can
// return the authoritative result instead of inviting a duplicate retry after
// 30 seconds while the original state change is still completing.
const NO_REQUEST_TIMEOUT: null = null

async function request<T>(
  path: string,
  init?: RequestInit,
  timeoutMs: number | null = REQUEST_TIMEOUT_MS,
): Promise<T> {
  const controller = new AbortController()
  const callerSignal = init?.signal
  let timedOut = false
  const forwardAbort = () => controller.abort(callerSignal?.reason)
  if (callerSignal?.aborted) forwardAbort()
  else callerSignal?.addEventListener('abort', forwardAbort, { once: true })
  const timeout = timeoutMs === null ? undefined : globalThis.setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)

  try {
    const response = await fetch(path, {
      credentials: 'same-origin',
      cache: 'no-store',
      ...init,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
        ...init?.headers,
      },
    })
    if (!response.ok) {
      let message = `${response.status} ${response.statusText}`
      let body: { detail?: unknown; message?: string } | undefined
      try {
        body = (await response.json()) as { detail?: unknown; message?: string }
        if (typeof body.detail === 'string') message = body.detail
        else if (body.message) message = body.message
      } catch (error) {
        // Abort still needs to propagate while the response body is being read.
        if (controller.signal.aborted) throw error
        // The status text is still useful for non-JSON failures.
      }
      throw new ApiError(message, response.status, body)
    }
    if (response.status === 204) return undefined as T
    if (!response.headers.get('content-type')?.includes('application/json')) return undefined as T
    return await response.json() as T
  } catch (error) {
    if (timedOut) {
      throw new ApiError('The request timed out. Check the node connection and retry.', 408)
    }
    throw error
  } finally {
    if (timeout !== undefined) globalThis.clearTimeout(timeout)
    callerSignal?.removeEventListener('abort', forwardAbort)
  }
}

async function requestWithFallback<T>(
  primary: string,
  fallback: string,
  init?: RequestInit,
  timeoutMs: number | null = REQUEST_TIMEOUT_MS,
) {
  try {
    return await request<T>(primary, init, timeoutMs)
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 404) throw error
    return request<T>(fallback, init, timeoutMs)
  }
}

export interface ChatStreamOptions {
  signal?: AbortSignal
  onUpdate?: (update: ChatStreamUpdate) => void
  // Forwarded to the engine as `seed` so parallel sessions sample the same
  // prompt differently. Omitted from the request when undefined.
  seed?: number
}

function positiveNumber(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined
}

// ---------- multiplexed chat streaming ----------
// Browsers cap HTTP/1.1 connections to an origin at six, so a chat fan-out
// wider than that queues the surplus sessions invisibly in the socket pool
// (background polling permanently occupies a socket or two of it). One
// WebSocket is not part of that pool, so every chat session rides this
// shared socket; the server tags each upstream SSE chunk with its stream
// id. When the endpoint is unavailable (older controller, blocked socket)
// callers fall back to the classic per-request HTTP streaming.
const MUX_CONNECT_TIMEOUT_MS = 2500
const MUX_MAX_BODY_CHARS = 512 * 1024

class MuxUnavailable extends Error {}

type MuxStreamHandlers = {
  onChunk: (text: string) => void
  onChunkError: (error: unknown) => void
  onDone: () => void
  onServerError: (message: string) => void
  onTransportFailure: () => void
}

const muxStreams = new Map<string, MuxStreamHandlers>()
let mux: { socket: WebSocket; ready: Promise<void> } | null = null

function muxUrl(): string {
  const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${scheme}//${window.location.host}/api/v1/chat/ws`
}

function getMux(): { socket: WebSocket; ready: Promise<void> } {
  if (mux) return mux
  const socket = new WebSocket(muxUrl())
  let settleReady!: { resolve: () => void; reject: (error: Error) => void }
  const ready = new Promise<void>((resolve, reject) => { settleReady = { resolve, reject } })
  const entry = { socket, ready }
  mux = entry
  socket.onopen = () => settleReady.resolve()
  socket.onerror = () => settleReady.reject(new MuxUnavailable('The chat socket could not open'))
  socket.onclose = () => {
    if (mux === entry) mux = null
    settleReady.reject(new MuxUnavailable('The chat socket closed'))
    muxStreams.forEach((handlers) => handlers.onTransportFailure())
    muxStreams.clear()
  }
  socket.onmessage = (event) => {
    if (typeof event.data !== 'string') return
    let frame: Record<string, unknown>
    try {
      frame = JSON.parse(event.data) as Record<string, unknown>
    } catch {
      return
    }
    const id = typeof frame.id === 'string' ? frame.id : undefined
    const handlers = id === undefined ? undefined : muxStreams.get(id)
    if (!handlers) return
    if (typeof frame.chunk === 'string') {
      // The fetch loop used to own this try/catch. On a shared socket a throw
      // from the reader's parser would escape into the WebSocket event
      // handler instead, stranding the stream in the sending state and
      // leaving the upstream (untimed out by the HTTP transport) running.
      // A parse failure therefore ends only its own stream: the offending
      // stream is stopped server-side and the socket stays open for peers.
      try {
        handlers.onChunk(frame.chunk)
      } catch (error) {
        muxStreams.delete(id!)
        try { socket.send(JSON.stringify({ op: 'stop', id })) } catch { /* already gone */ }
        handlers.onChunkError(error)
      }
    } else if (frame.done === true) {
      muxStreams.delete(id!)
      handlers.onDone()
    } else if (frame.error !== undefined) {
      muxStreams.delete(id!)
      handlers.onServerError(String(frame.error))
    } else if (frame.cancelled === true) {
      muxStreams.delete(id!)
      handlers.onServerError('The stream was cancelled')
    }
  }
  return entry
}

function streamChatOverMux(
  body: Record<string, unknown>,
  signal: AbortSignal | undefined,
  onChunk: (text: string) => void,
  isComplete: () => boolean,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const id = `ws-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
    const entry = getMux()
    let settled = false
    let started = false
    const onAbort = () => {
      // Mirrors an HTTP client disconnect: the server aborts the upstream.
      try { entry.socket.send(JSON.stringify({ op: 'stop', id })) } catch { /* already gone */ }
      settle(() => {
        const error = new Error('Aborted')
        error.name = 'AbortError'
        reject(error)
      })
    }
    // Guards only the handshake: once the stream is running, upstream
    // latency is the proxy's problem to time out.
    const guard = setTimeout(() => {
      settle(() => reject(new MuxUnavailable('The chat socket did not open')))
    }, MUX_CONNECT_TIMEOUT_MS)
    const cleanup = () => {
      muxStreams.delete(id)
      clearTimeout(guard)
      signal?.removeEventListener('abort', onAbort)
    }
    const settle = (finish: () => void) => {
      if (settled) return
      settled = true
      cleanup()
      finish()
    }
    if (signal) {
      if (signal.aborted) { onAbort(); return }
      signal.addEventListener('abort', onAbort, { once: true })
    }
    muxStreams.set(id, {
      onChunk: (text) => {
        started = true
        onChunk(text)
        // The server only emits its terminal frame once the upstream
        // generator ends, and llama.cpp keeps that generator reading after
        // `[DONE]`, so completing on the SSE sentinel is the client's job —
        // exactly as the fetch loop did when it broke out on `doneReceived`.
        // Stop the upstream explicitly to keep its slot and budget free.
        if (isComplete()) {
          try { entry.socket.send(JSON.stringify({ op: 'stop', id })) } catch { /* already gone */ }
          settle(resolve)
        }
      },
      // Data-plane failures reject outright: replaying them over fetch would
      // issue a second completion for the same prompt.
      onChunkError: (error) => settle(() => reject(
        error instanceof Error ? error : new Error(String(error)),
      )),
      onDone: () => settle(resolve),
      onServerError: (message) => settle(() => reject(new Error(message))),
      onTransportFailure: () => settle(() => reject(
        started
          ? new Error('The chat connection dropped mid-stream')
          : new MuxUnavailable('The chat socket closed'),
      )),
    })
    entry.ready.then(() => {
      if (settled) return
      try {
        entry.socket.send(JSON.stringify({ op: 'start', id, body }))
        clearTimeout(guard)
      } catch {
        settle(() => reject(new MuxUnavailable('The chat socket send failed')))
      }
    }, (error: unknown) => {
      settle(() => reject(error instanceof MuxUnavailable
        ? error
        : new MuxUnavailable(String((error as Error)?.message ?? error))))
    })
  })
}

async function streamChat(model: string, messages: ChatMessage[], options: ChatStreamOptions = {}): Promise<ChatStreamResult> {
  const startedAt = performance.now()
  const requestBody: Record<string, unknown> = {
    model,
    messages,
    stream: true,
    stream_options: { include_usage: true },
    ...(options.seed === undefined ? {} : { seed: options.seed }),
  }

  let buffer = ''
  let eventData: string[] = []
  let content = ''
  let reasoning = ''
  let usage: ChatUsage | undefined
  let firstTokenAt: number | undefined
  let nativePromptRate: number | undefined
  let nativeOutputRate: number | undefined
  let doneReceived = false
  let terminalSeen = false

  // Both sources of the streamed Output speed pill are instantaneous
  // numbers that bounce: engine timings are a per-token estimate that
  // oscillates, and the usage-derived fallback divides a token count that
  // only moves in bursts, so the rate sags between bursts and jumps at
  // each one. Sampling either at chunk cadence makes the pill flicker up
  // and down. Feed both through an exponential moving average with a
  // ~750 ms time constant (time-weighted, so chunk cadence cannot bias it)
  // and republish metrics at most four times a second — text still
  // streams every chunk, but re-rendering the same instantaneous estimate
  // sixty times a second is what readers see flicker. The terminal
  // measurement skips the smoothing: the number shown after the stream
  // closes is the unfiltered one.
  const OUTPUT_RATE_EMA_TAU_MS = 750
  const METRICS_PUBLISH_INTERVAL_MS = 250
  let smoothedOutputRate: number | undefined
  let lastRateSampleAt: number | undefined
  let lastMetricsPublishedAt = Number.NEGATIVE_INFINITY

  const metricsAt = (now: number, smooth: boolean): ChatResponseMetrics => {
    const ttftMs = firstTokenAt === undefined ? undefined : Math.max(0, firstTokenAt - startedAt)
    const promptTokens = positiveNumber(usage?.prompt_tokens)
    const completionTokens = positiveNumber(usage?.completion_tokens)
    const generationMs = firstTokenAt === undefined ? undefined : now - firstTokenAt
    let outputRate = nativeOutputRate ?? (
      completionTokens !== undefined && completionTokens >= 2 && generationMs !== undefined && generationMs >= 50
        ? completionTokens / (generationMs / 1000)
        : undefined
    )
    if (smooth) {
      if (outputRate !== undefined) {
        const sampleGap = lastRateSampleAt === undefined ? 0 : Math.max(0, now - lastRateSampleAt)
        lastRateSampleAt = now
        const weight = 1 - Math.exp(-sampleGap / OUTPUT_RATE_EMA_TAU_MS)
        smoothedOutputRate = smoothedOutputRate === undefined
          ? outputRate
          : smoothedOutputRate + (outputRate - smoothedOutputRate) * weight
      }
      outputRate = smoothedOutputRate
    }
    return {
      // Only the engine can measure prefill; deriving a rate from TTFT would
      // fold queue wait, proxy hops, and the first decode step into it.
      prompt_tokens_per_second: nativePromptRate,
      ttft_ms: ttftMs,
      output_tokens_per_second: outputRate,
      prompt_tokens: promptTokens,
      completion_tokens: completionTokens,
    }
  }

  const publish = (update: Omit<ChatStreamUpdate, 'metrics'> = {}) => {
    const now = performance.now()
    if (now - lastMetricsPublishedAt < METRICS_PUBLISH_INTERVAL_MS) {
      // Hold the last published metrics; the deltas flow through untouched.
      options.onUpdate?.({ ...update, metrics: undefined })
      return
    }
    lastMetricsPublishedAt = now
    options.onUpdate?.({ ...update, metrics: metricsAt(now, true) })
  }

  const consumeData = (data: string) => {
    if (!data) return
    if (data === '[DONE]') {
      doneReceived = true
      terminalSeen = true
      return
    }
    let payload: Record<string, unknown>
    try {
      payload = JSON.parse(data) as Record<string, unknown>
    } catch {
      throw new Error('The model returned malformed stream data')
    }
    const streamError = payload.error
    if (streamError) {
      const message = typeof streamError === 'string'
        ? streamError
        : String((streamError as { message?: unknown }).message ?? 'The model stream failed')
      throw new Error(message)
    }
    const choices = Array.isArray(payload.choices) ? payload.choices : []
    const choice = choices[0] as { delta?: Record<string, unknown>; finish_reason?: unknown } | undefined
    if (choice?.finish_reason !== undefined && choice.finish_reason !== null) terminalSeen = true
    const delta = choice?.delta
    const contentDelta = typeof delta?.content === 'string' ? delta.content : ''
    const reasoningDelta = typeof delta?.reasoning_content === 'string'
      ? delta.reasoning_content
      : typeof delta?.reasoning === 'string' ? delta.reasoning : ''
    if ((contentDelta || reasoningDelta) && firstTokenAt === undefined) firstTokenAt = performance.now()
    content += contentDelta
    reasoning += reasoningDelta
    if (payload.usage && typeof payload.usage === 'object') usage = payload.usage as ChatUsage
    const timings = payload.timings && typeof payload.timings === 'object'
      ? payload.timings as Record<string, unknown>
      : undefined
    nativePromptRate = positiveNumber(timings?.prompt_per_second) ?? nativePromptRate
    nativeOutputRate = positiveNumber(timings?.predicted_per_second) ?? nativeOutputRate
    if (contentDelta || reasoningDelta || payload.usage || timings) {
      publish({ content: contentDelta || undefined, reasoning: reasoningDelta || undefined })
    }
  }

  const consumeLine = (rawLine: string) => {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine
    if (line === '') {
      if (eventData.length) consumeData(eventData.join('\n'))
      eventData = []
    } else if (line.startsWith('data:')) {
      eventData.push(line.slice(5).trimStart())
    }
  }

  // SSE framing is transport-agnostic: the fetch path feeds decoded bytes,
  // the mux path feeds whole upstream chunks, and both end in finalize().
  const feedText = (text: string) => {
    buffer += text
    let newline = buffer.indexOf('\n')
    while (newline >= 0 && !doneReceived) {
      consumeLine(buffer.slice(0, newline))
      buffer = buffer.slice(newline + 1)
      newline = buffer.indexOf('\n')
    }
  }

  const finalize = (): ChatStreamResult => {
    if (!doneReceived) {
      if (buffer) consumeLine(buffer)
      if (eventData.length) consumeData(eventData.join('\n'))
    }
    if (!terminalSeen) throw new Error('The model response stream ended unexpectedly')
    return {
      message: { role: 'assistant', content },
      reasoning,
      usage,
      metrics: metricsAt(performance.now(), false),
    }
  }

  if (typeof WebSocket !== 'undefined'
    && JSON.stringify(requestBody).length <= MUX_MAX_BODY_CHARS) {
    try {
      await streamChatOverMux(requestBody, options.signal, feedText, () => doneReceived)
      return finalize()
    } catch (error) {
      // Anything but a never-started transport failure is the caller's
      // problem (AbortError, upstream errors, mid-stream drops).
      if (!(error instanceof MuxUnavailable)) throw error
    }
  }

  const response = await fetch('/v1/chat/completions', {
    method: 'POST',
    credentials: 'same-origin',
    cache: 'no-store',
    headers: { Accept: 'text/event-stream', 'Content-Type': 'application/json' },
    body: JSON.stringify(requestBody),
    signal: options.signal,
  })
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try {
      const body = await response.json() as { detail?: unknown; message?: string }
      if (typeof body.detail === 'string') message = body.detail
      else if (body.message) message = body.message
    } catch {
      // Keep the HTTP status for non-JSON failures.
    }
    throw new ApiError(message, response.status)
  }
  if (!response.headers.get('content-type')?.includes('text/event-stream')) {
    throw new Error('The model returned a non-streaming response')
  }
  if (!response.body) throw new Error('The model returned an empty response stream')

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  try {
    while (true) {
      const { value, done } = await reader.read()
      feedText(decoder.decode(value, { stream: !done }))
      if (doneReceived || done) break
    }
    return finalize()
  } catch (error) {
    await reader.cancel().catch(() => undefined)
    throw error
  } finally {
    reader.releaseLock()
  }
}

function normalizeLegacyLog(message: string): LogEntry {
  const match = message.match(/^(?:(\d{2}:\d{2}:\d{2})\s+)?(debug|info|warn(?:ing)?|error|critical|fatal)\b\s*(.*)$/i)
  if (!match) return { level: 'info', message }

  const [, timestamp, rawLevel, remainder] = match
  const level = rawLevel.toLowerCase() === 'warn' ? 'warning' : rawLevel.toLowerCase()
  return {
    ...(timestamp ? { timestamp } : {}),
    level,
    message: remainder || message,
  }
}

export interface WireDeployment {
  id: string
  alias: string
  runtime: RuntimeKind
  kind: 'managed' | 'external'
  model: { repository: string; revision?: string; artifact?: string; quantization?: string }
  served_model?: string
  served_models?: string[]
  status: Deployment['status']
  container_name?: string
  settings?: Deployment['settings']
  base_url_set?: boolean
  port?: number
  node_ids?: string[]
  selected_nodes?: Deployment['selected_nodes']
  deployment_mode?: string
  instances?: Deployment['instances']
  replicas?: Deployment['replicas']
  required_node_count?: number
  instance_node_count?: number
  occupied_node_ids?: string[]
  parallel_rank_count?: number
  flexible_node_count?: boolean
  single_host_topology_replayable?: boolean
  distributed_host_topology_replayable?: boolean
  model_revision?: string
  created_at?: string
  last_deployed_at?: string | number
  desired_state?: 'running' | 'stopped'
  launch_phase?: string
  launch_message?: string
  last_used_at?: number | null
  promotable?: boolean
  controllable?: boolean
  logs_available?: boolean
  removable?: boolean
  has_start_hook?: boolean
  has_stop_hook?: boolean
  has_settings_env_file?: boolean
  direct_start?: boolean
  selector_warnings?: string[]
}

interface WireDeploymentDetail extends WireDeployment {
  runtime_file_mounts?: RuntimeFileMount[]
  editable: boolean
  edit_reason?: string | null
  edit_mode?: string | null
  settings_env?: DeploymentSettingsEnv | null
  restart_required?: boolean
  desired_state: 'running' | 'stopped'
  extra_args: string[]
  command_flags?: string
  launch_controls: DeploymentLaunchControls
  gpu_memory_utilization?: number | null
  gpu_memory_gb?: number | null
  sg_tp_size?: number | null
  sg_cpu_affinity?: string | null
  sg_mem_fraction?: number | null
  image?: string | null
  environment?: Record<string, string>
}

interface WireBenchmark {
  id: string
  created_at: string
  deployment_id?: string
  model: { repository: string; revision?: string; artifact?: string; quantization?: string }
  runtime: RuntimeKind
  hardware?: BenchmarkHardware & { gpu_model?: string }
  hardware_key?: string
  hardware_label?: string
  configuration?: Record<string, unknown>
  input_tokens: number
  output_tokens: number
  latency_ms: number
  ttft_ms?: number | null
  generation_tokens_per_second?: number | null
  cold_start?: boolean
  eligible_for_community: boolean
  sync_state?: BenchmarkSample['sync_state']
}

export function deploymentFromWire(item: WireDeployment): Deployment {
  return {
    id: item.id,
    alias: item.alias,
    model_id: item.model.repository,
    served_model: item.served_model,
    served_models: item.served_models,
    model_revision: item.model_revision ?? item.model.revision,
    runtime: item.runtime,
    status: item.status,
    managed: item.kind === 'managed',
    promotable: item.promotable,
    controllable: item.controllable,
    logs_available: item.logs_available,
    removable: item.removable,
    settings: {
      ...item.settings,
      port: item.port,
      quantization: item.model.quantization,
      artifact: item.settings?.artifact || item.model.artifact,
    },
    deployment_mode: item.deployment_mode,
    instances: item.instances,
    replicas: item.replicas,
    required_node_count: item.required_node_count,
    instance_node_count: item.instance_node_count,
    occupied_node_ids: item.occupied_node_ids,
    parallel_rank_count: item.parallel_rank_count,
    flexible_node_count: item.flexible_node_count,
    single_host_topology_replayable: item.single_host_topology_replayable,
    distributed_host_topology_replayable: item.distributed_host_topology_replayable,
    node_ids: item.node_ids,
    selected_nodes: item.selected_nodes,
    created_at: item.created_at,
    last_deployed_at: item.last_deployed_at,
    desired_state: item.desired_state,
    launch_phase: item.launch_phase,
    launch_message: item.launch_message,
    last_used_at: item.last_used_at,
    has_start_hook: item.has_start_hook,
    has_stop_hook: item.has_stop_hook,
    has_settings_env_file: item.has_settings_env_file,
    direct_start: item.direct_start,
    selector_warnings: item.selector_warnings,
  }
}

function deploymentDetailFromWire(item: WireDeploymentDetail): DeploymentDetail {
  return {
    ...deploymentFromWire(item),
    runtime_file_mounts: item.runtime_file_mounts ?? item.settings?.runtime_file_mounts,
    editable: item.editable,
    edit_reason: item.edit_reason,
    edit_mode: item.edit_mode,
    settings_env: item.settings_env ?? undefined,
    restart_required: item.restart_required,
    desired_state: item.desired_state,
    extra_args: item.extra_args ?? [],
    command_flags: item.command_flags,
    launch_controls: item.launch_controls ?? {},
    gpu_memory_utilization: item.gpu_memory_utilization,
    gpu_memory_gb: item.gpu_memory_gb,
    sg_tp_size: item.sg_tp_size,
    sg_mem_fraction: item.sg_mem_fraction,
    sg_cpu_affinity: item.sg_cpu_affinity ?? item.settings?.sg_cpu_affinity,
    image: item.image ?? undefined,
    environment: item.environment ?? {},
  }
}

interface WireSyncStatus {
  consent: boolean
  pairing?: { status?: string; token_invalid?: boolean }
  outbox?: Record<string, number>
  upload_configured?: boolean
}

export function syncStatusFromWire(data: WireSyncStatus): SyncStatus {
  return {
    sharing_enabled: data.consent,
    account_paired: data.pairing?.status === 'paired',
    token_invalid: Boolean(data.pairing?.token_invalid),
    upload_configured: Boolean(data.upload_configured),
    pending_count: (data.outbox?.pending ?? 0) + (data.outbox?.waiting_for_account ?? 0),
    synced_count: data.outbox?.synced ?? 0,
    failed_count: data.outbox?.failed ?? 0,
  }
}

function queryString(values: Record<string, string | number | undefined>) {
  const params = new URLSearchParams()
  Object.entries(values).forEach(([key, value]) => {
    if (value !== undefined && value !== '') params.set(key, String(value))
  })
  const query = params.toString()
  return query ? `?${query}` : ''
}

export const api = {
  dashboard: {
    stats: (signal?: AbortSignal) => request<SystemStats>(
      '/api/stats', { signal }, DASHBOARD_CORE_TIMEOUT_MS,
    ),
    admission: (signal?: AbortSignal) => request<Record<string, AdmissionStats>>(
      '/api/inference-queue', { signal }, DASHBOARD_CORE_TIMEOUT_MS,
    ),
    deployments: (signal?: AbortSignal): Promise<Deployment[]> => (
      api.deployments.list(signal)
    ),
    sync: (signal?: AbortSignal): Promise<SyncStatus> => (
      api.benchmarks.syncStatus(signal)
    ),
    nodes: (signal?: AbortSignal): Promise<NodeInventoryItem[]> => (
      api.nodes.list(signal)
    ),
  },
  catalog: {
    search: (query = '', runtime?: string, cursor?: string, signal?: AbortSignal) =>
      request<CatalogResponse>(
        `/api/v1/catalog/models${queryString({ q: query, runtime, cursor, limit: 100 })}`,
        { signal },
      ),
    details: (id: string, signal?: AbortSignal) =>
      request<{ model: CatalogResponse['items'][number]; aggregates: BenchmarkAggregate[] }>(
        `/api/v1/catalog/models/${encodeURIComponent(id)}`,
        { signal },
      ),
    model: (id: string, signal?: AbortSignal) => api.catalog.details(id, signal),
  },
  deployments: {
    list: async (signal?: AbortSignal) => {
      const data = await request<{ items: WireDeployment[] }>(
        '/api/v1/deployments', { signal }, DEPLOYMENTS_TIMEOUT_MS,
      )
      return data.items.map(deploymentFromWire)
    },
    get: async (id: string, signal?: AbortSignal) => {
      const data = await request<WireDeploymentDetail>(`/api/v1/deployments/${encodeURIComponent(id)}`, { signal })
      return deploymentDetailFromWire(data)
    },
    update: async (id: string, input: DeploymentUpdateInput | SavedDeploymentUpdateInput | EnvFileDeploymentUpdateInput) => {
      const data = await request<WireDeploymentDetail>(`/api/v1/deployments/${encodeURIComponent(id)}/settings`, {
        method: 'PUT',
        body: JSON.stringify(input),
      })
      return deploymentDetailFromWire(data)
    },
    previewFlags: (
      runtime: RuntimeKind,
      input: DeploymentUpdateInput,
      deployment: Pick<DeploymentDetail, 'managed' | 'model_revision' | 'settings'>,
      signal?: AbortSignal,
    ) => request<RuntimeFlagsPreview>('/api/v1/runtime-flags/preview', {
      method: 'POST',
      body: JSON.stringify({
        runtime,
        managed: deployment.managed,
        model_revision: deployment.managed ? deployment.model_revision : undefined,
        quantization: deployment.managed ? deployment.settings.quantization : undefined,
        dtype: deployment.managed ? deployment.settings.dtype : undefined,
        extra_args: input.extra_args,
        environment: input.environment,
        launch_controls: input.launch_controls,
        gpu_memory_utilization: input.gpu_memory_utilization,
        sg_tp_size: input.sg_tp_size,
        sg_mem_fraction: input.sg_mem_fraction,
      }),
      signal,
    }),
    create: async (input: CreateDeploymentInput) => {
      const data = await request<WireDeployment>('/api/v1/deployments', {
        method: 'POST',
        body: JSON.stringify({
          model: input.model_id,
          alias: input.alias,
          runtime: input.runtime,
          kind: input.managed ? 'managed' : 'external',
          base_url: input.endpoint_url || undefined,
          api_key: input.api_key || undefined,
          settings: input.settings,
          quantization: input.settings.quantization,
          // Saved deployments record node preferences for every managed
          // runtime (Llama server included); launch honours or overrides them.
          node_ids: input.managed ? input.node_ids : undefined,
          deployment_mode: input.managed ? input.deployment_mode : undefined,
        }),
      }, NO_REQUEST_TIMEOUT)
      return deploymentFromWire(data)
    },
    clone: async (id: string) => {
      const data = await request<WireDeployment>(`/api/v1/deployments/${encodeURIComponent(id)}/clone`, {
        method: 'POST',
      })
      return deploymentFromWire(data)
    },
    preparePreflight: (id: string, nodeIds: string[], signal?: AbortSignal, targetDriveIds?: Record<string, string>) => request<RecipePreparationPlan>(
      `/api/v1/deployments/${encodeURIComponent(id)}/prepare/preflight`,
      {
        method: 'POST',
        body: JSON.stringify({
          node_ids: nodeIds,
          target_drive_ids: targetDriveIds && Object.keys(targetDriveIds).length ? targetDriveIds : undefined,
        }),
        signal,
      },
    ),
    prepare: (id: string, nodeIds: string[], downloadNodeId?: string, targetDriveIds?: Record<string, string>) => request<RecipePreparationResult>(
      `/api/v1/deployments/${encodeURIComponent(id)}/prepare`,
      {
        method: 'POST',
        body: JSON.stringify({
          node_ids: nodeIds,
          download_node_id: downloadNodeId || undefined,
          target_drive_ids: targetDriveIds && Object.keys(targetDriveIds).length ? targetDriveIds : undefined,
        }),
      },
      NO_REQUEST_TIMEOUT,
    ),
    action: async (id: string, action: 'start' | 'stop' | 'remove' | 'add_instance', nodeIds?: string[], additionalNodeIds?: string[], promote = false, instance?: number) => {
      if (action === 'remove') {
        return request<void>(
          `/api/v1/deployments/${encodeURIComponent(id)}`,
          { method: 'DELETE' },
          NO_REQUEST_TIMEOUT,
        )
      }
      const payload = action === 'add_instance' && nodeIds?.length
        ? { node_ids: nodeIds }
        : action === 'start' && additionalNodeIds?.length
        ? { additional_node_ids: additionalNodeIds }
        : action === 'start' && nodeIds?.length ? { node_ids: nodeIds, promote: promote || undefined } : instance !== undefined
          ? { instance }
          : undefined
      const data = await request<WireDeployment>(`/api/v1/deployments/${encodeURIComponent(id)}/${action}`, {
        method: 'POST',
        body: payload ? JSON.stringify(payload) : undefined,
      }, NO_REQUEST_TIMEOUT)
      return deploymentFromWire(data)
    },
    logs: async (id: string, tail = 300): Promise<DeploymentLogsResponse> => {
      return request<DeploymentLogsResponse>(`/api/v1/deployments/${encodeURIComponent(id)}/logs?tail=${tail}`)
    },
    rename: async (id: string, alias: string) => {
      const data = await request<WireDeployment>(`/api/v1/deployments/${encodeURIComponent(id)}`, {
        method: 'PATCH',
        body: JSON.stringify({ alias }),
      })
      return deploymentFromWire(data)
    },
  },
  recipes: {
    list: async (signal?: AbortSignal) => {
      const data = await request<{ items: SavedConfiguration[] }>('/api/v1/recipes', { signal })
      return data.items
    },
    get: (id: string, signal?: AbortSignal) =>
      request<SavedConfigurationDetail>(`/api/v1/recipes/${encodeURIComponent(id)}`, { signal }),
    update: (id: string, input: RecipeUpdateInput) =>
      request<SavedConfigurationDetail>(`/api/v1/recipes/${encodeURIComponent(id)}`, {
        method: 'PUT',
        body: JSON.stringify(input),
      }),
    remove: (id: string) => request<void>(
      `/api/v1/recipes/${encodeURIComponent(id)}`,
      { method: 'DELETE' },
    ),
    importFromContainer: (containerName: string) => request<SavedConfigurationDetail>(
      `/api/containers/${encodeURIComponent(containerName)}/recipe`,
      { method: 'POST' },
    ),
    deploy: (id: string, nodeIds: string[]) => request<WireDeployment>(
      `/api/v1/recipes/${encodeURIComponent(id)}/deploy`,
      { method: 'POST', body: JSON.stringify({ node_ids: nodeIds }) },
      NO_REQUEST_TIMEOUT,
    ).then(deploymentFromWire),
  },
  nodes: {
    list: async (signal?: AbortSignal): Promise<NodeInventoryItem[]> => {
      const data = await request<{ items: NodeInventoryItem[] }>('/api/v1/nodes', { signal })
      return data.items
    },
    rename: (id: string, input: RenameNodeInput) => request<NodeInventoryItem>(`/api/v1/nodes/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(input),
    }),
    setDashboardHidden: (id: string, hidden_from_dashboard: boolean) => request<Pick<NodeInventoryItem, 'id' | 'hidden_from_dashboard'>>(`/api/v1/nodes/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify({ hidden_from_dashboard }),
    }),
    remove: (id: string, force = false) => request<{ ok: boolean; node_id: string; forced: boolean }>(
      `/api/v1/nodes/${encodeURIComponent(id)}${force ? '?force=true' : ''}`,
      { method: 'DELETE' },
    ),
  },
  routeros: {
    presence: (signal?: AbortSignal) => request<RouterOSPresence>('/api/v1/routeros/presence', { signal }),
    get: (signal?: AbortSignal) => request<RouterOSOverview>('/api/v1/routeros', { signal }),
    connect: (nodeId: string, input: RouterOSConnectionInput) => request<RouterOSNodeOverview>(
      `/api/v1/routeros/nodes/${encodeURIComponent(nodeId)}/connection`,
      { method: 'PUT', body: JSON.stringify(input) },
    ),
    disconnect: (nodeId: string) => request<void>(
      `/api/v1/routeros/nodes/${encodeURIComponent(nodeId)}/connection`,
      { method: 'DELETE' },
    ),
    updateFanSettings: (nodeId: string, settings: Record<string, unknown>) => request<RouterOSNodeOverview>(
      `/api/v1/routeros/nodes/${encodeURIComponent(nodeId)}/fan-settings`,
      { method: 'PATCH', body: JSON.stringify(settings) },
      NO_REQUEST_TIMEOUT,
    ),
  },
  fanControl: {
    get: (signal?: AbortSignal) => request<FanControlOverview>('/api/v1/fan-control', { signal }),
    setMaxSpeed: (nodeId: string, enabled: boolean) => request<FanMaxSpeedResult>(
      `/api/v1/fan-control/nodes/${encodeURIComponent(nodeId)}/max-speed`,
      { method: 'PATCH', body: JSON.stringify({ enabled }) },
    ),
    updateSettings: (
      nodeId: string,
      mode: FanControlMode,
      activeSettings: FanCurveSettings | FanPidSettings | FanHysteresisSettings | FanManualSettings,
      expectedMode: FanControlMode,
    ) => request<FanSettingsUpdateResult>(
      `/api/v1/fan-control/nodes/${encodeURIComponent(nodeId)}/settings`,
      { method: 'PATCH', body: JSON.stringify({ mode, active_settings: activeSettings, expected_mode: expectedMode }) },
    ),
  },
  onboarding: {
    get: (signal?: AbortSignal) => request<OnboardingStatus>(
      '/api/v1/onboarding', { signal }, CONTROLLER_BOOTSTRAP_TIMEOUT_MS,
    ),
    join: (input: JoinClusterInput) => request<OnboardingStatus>('/api/v1/onboarding/join', {
      method: 'POST',
      body: JSON.stringify(input),
    }),
    leave: () => request<OnboardingStatus>('/api/v1/onboarding/leave', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  },
  controllerTransfer: {
    get: (signal?: AbortSignal) => request<ControllerTransferStatus>(
      '/api/v1/controller-transfer', { signal },
    ),
    preflight: (targetNodeId: string) => request<ControllerTransferPreflight>(
      '/api/v1/controller-transfer/preflight',
      { method: 'POST', body: JSON.stringify({ target_node_id: targetNodeId }) },
    ),
    start: (targetNodeId: string, confirm: string) => request<ControllerTransferStatus>(
      '/api/v1/controller-transfer',
      { method: 'POST', body: JSON.stringify({ target_node_id: targetNodeId, confirm }) },
      NO_REQUEST_TIMEOUT,
    ),
    cancel: () => request<ControllerTransferStatus>('/api/v1/controller-transfer/cancel', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
    resume: () => request<ControllerTransferStatus>('/api/v1/controller-transfer/resume', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  },
  chat: (model: string, messages: ChatMessage[], signal?: AbortSignal) =>
    request<ChatCompletionResponse>('/v1/chat/completions', {
      method: 'POST',
      body: JSON.stringify({ model, messages, stream: false }),
      signal,
    }, NO_REQUEST_TIMEOUT),
  chatStream: streamChat,
  benchmarkRunner: {
    status: (signal?: AbortSignal) => request<BenchmarkRunnerStatus>('/api/v1/benchmark-runner/status', { signal }),
    install: () => request<BenchmarkRunnerStatus>('/api/v1/benchmark-runner/install', { method: 'POST' }, NO_REQUEST_TIMEOUT),
    models: async (signal?: AbortSignal): Promise<BenchmarkRunnerModel[]> => {
      const data = await request<{ items: BenchmarkRunnerModel[] }>('/api/v1/benchmark-runner/models', { signal })
      return data.items
    },
    start: (config: BenchmarkRunnerRunConfig) => request<BenchmarkRunnerRunDetail>('/api/v1/benchmark-runner/runs', {
      method: 'POST',
      body: JSON.stringify(config),
    }, NO_REQUEST_TIMEOUT),
    list: async (signal?: AbortSignal): Promise<BenchmarkRunnerRunSummary[]> => {
      const data = await request<{ items: BenchmarkRunnerRunSummary[] }>('/api/v1/benchmark-runner/runs', { signal })
      return data.items
    },
    get: (id: string, signal?: AbortSignal) =>
      request<BenchmarkRunnerRunDetail>(`/api/v1/benchmark-runner/runs/${encodeURIComponent(id)}`, { signal }),
    cancel: (id: string) => request<BenchmarkRunnerRunDetail>(
      `/api/v1/benchmark-runner/runs/${encodeURIComponent(id)}/cancel`,
      { method: 'POST' },
    ),
    remove: (id: string) => request<void>(
      `/api/v1/benchmark-runner/runs/${encodeURIComponent(id)}`,
      { method: 'DELETE' },
    ),
    csvUrl: (id: string) => `/api/v1/benchmark-runner/runs/${encodeURIComponent(id)}/csv`,
  },
  benchmarks: {
    list: async (signal?: AbortSignal): Promise<BenchmarkSample[]> => {
      const data = await request<{ items: Array<WireBenchmark & { sample_count?: number }> }>('/api/v1/benchmark-history/models', { signal })
      return data.items.map((item) => ({
        id: item.id,
        deployment_id: item.deployment_id,
        model_id: item.model.repository,
        model_revision: item.model.revision,
        runtime: item.runtime,
        quantization: item.model.quantization,
        hardware_class: item.hardware?.hardware_class ?? item.hardware?.gpu_model,
        hardware: item.hardware,
        hardware_key: item.hardware_key,
        hardware_label: item.hardware_label,
        input_tokens: item.input_tokens,
        output_tokens: item.output_tokens,
        latency_ms: item.latency_ms,
        ttft_ms: item.ttft_ms,
        tokens_per_second: item.generation_tokens_per_second,
        cold_start: item.cold_start,
        upload_eligible: item.eligible_for_community,
        sync_state: item.sync_state ?? 'local',
        created_at: item.created_at,
        sample_count: item.sample_count,
      }))
    },
    deleteLocalModel: (modelId: string): Promise<void> => request(
      `/api/v1/benchmark-history/models/${encodeURIComponent(modelId)}`,
      { method: 'DELETE' },
    ),
    models: async (signal?: AbortSignal): Promise<BenchmarkModelSummary[]> => {
      const data = await request<{ items: BenchmarkModelSummary[] }>('/api/v1/benchmark-models', { signal })
      return data.items
    },
    model: (modelId: string, signal?: AbortSignal): Promise<BenchmarkModelDetail> =>
      request<BenchmarkModelDetail>(`/api/v1/benchmark-models/${encodeURIComponent(modelId)}`, { signal }),
    aggregates: async (signal?: AbortSignal): Promise<CommunityAggregatesResponse> => {
      try {
        return await request<CommunityAggregatesResponse>('/api/v1/community/aggregates', { signal })
      } catch (error) {
        if (!(error instanceof ApiError) || error.status !== 401) throw error
        const session = await request<CommunitySession>('/api/v1/community/session', { signal })
        if (session.status !== 'signed-in') throw error
        return request<CommunityAggregatesResponse>('/api/v1/community/aggregates', { signal })
      }
    },
    syncStatus: async (signal?: AbortSignal): Promise<SyncStatus> => {
      const data = await request<WireSyncStatus>('/api/v1/community/sync', { signal })
      return syncStatusFromWire(data)
    },
    setConsent: async (sharing_enabled: boolean) => {
      const result = await request<{ cluster?: CommunityClusterSync }>('/api/v1/community/consent', {
        method: 'PUT',
        body: JSON.stringify({ enabled: sharing_enabled }),
      })
      return {
        ...await api.benchmarks.syncStatus(),
        cluster_errors: result.cluster?.errors ?? [],
      }
    },
    retry: async () => {
      await request<unknown>('/api/v1/community/retry', { method: 'POST' })
      return api.benchmarks.syncStatus()
    },
    deleteLocal: (id: string) =>
      request<void>(`/api/v1/benchmarks/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  },
  temperatureRuns: {
    list: (signal?: AbortSignal) => request<TemperatureRunsState>('/api/temperature-runs', { signal }),
    get: (id: string, signal?: AbortSignal) =>
      request<TemperatureRun>(`/api/temperature-runs/${encodeURIComponent(id)}`, { signal }),
    arm: (input: { node_id: string; target_temp_c: number; trigger_margin_pct: number }) =>
      request<TemperatureRun>('/api/temperature-runs', {
        method: 'POST',
        body: JSON.stringify(input),
      }),
    cancel: () => request<TemperatureRun>('/api/temperature-runs/cancel', { method: 'POST' }),
    rename: (id: string, name: string) =>
      request<TemperatureRun>(`/api/temperature-runs/${encodeURIComponent(id)}`, {
        method: 'PUT',
        body: JSON.stringify({ name }),
      }),
  },
  community: {
    authConfig: () => request<CommunityAuthConfig>('/api/v1/community/auth-config'),
    session: () => request<CommunitySession>('/api/v1/community/session'),
    pair: (idToken: string, refreshToken?: string) => request<CommunityPairResponse>('/api/v1/community/pair', {
      method: 'POST',
      body: JSON.stringify({
        id_token: idToken,
        ...(refreshToken ? { refresh_token: refreshToken } : {}),
      }),
    }),
    unpair: (idToken: string) => request<CommunityPairResponse>('/api/v1/community/pair', {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${idToken}` },
    }),
  },
  images: {
    patchBuilds: (signal?: AbortSignal) => request<{ items: PatchBuild[] }>('/api/v1/images/patch-builds', { signal }),
    createPatchBuild: (input: CreatePatchBuildInput) => request<PatchBuild>('/api/v1/images/patch-builds', { method: 'POST', body: JSON.stringify(input) }),
    list: async (signal?: AbortSignal): Promise<ContainerImage[]> => {
      const data = await requestWithFallback<ContainerImage[] | { items?: ContainerImage[]; images?: ContainerImage[] }>('/api/v1/images', '/api/images', {
        signal,
      })
      const images = Array.isArray(data) ? data : (data.items ?? data.images ?? [])
      return images.map((item) => {
        const firstTag = item.tags?.[0]
        const separator = firstTag?.lastIndexOf(':') ?? -1
        return {
          ...item,
          repository: item.repository ?? (separator > 0 ? firstTag?.slice(0, separator) : firstTag),
          tag: item.tag ?? (separator > 0 ? firstTag?.slice(separator + 1) : undefined),
          created_at: item.created_at ?? item.created,
          runtimes: item.runtimes ?? (item.is_vllm ? ['vllm'] : undefined),
          node_ids: item.node_ids ?? item.selected_nodes?.map((node) => node.id) ?? ['local'],
        }
      })
    },
    pull: async (image: string, nodeIds?: string[]): Promise<ImagePullResult> => {
      const result = await requestWithFallback<ImagePullResult>('/api/v1/images/pull', '/api/images/pull', {
        method: 'POST',
        body: JSON.stringify({ image, node_ids: nodeIds }),
      }, NO_REQUEST_TIMEOUT)
      return result ?? { ok: true, image, node_ids: nodeIds ?? ['local'], results: [] }
    },
    remove: (id: string) =>
      requestWithFallback<void>(
        `/api/v1/images/${encodeURIComponent(id)}`,
        `/api/images/${encodeURIComponent(id)}`,
        { method: 'DELETE' },
        NO_REQUEST_TIMEOUT,
      ),
  },
  storage: {
    get: (signal?: AbortSignal) => request<StorageState>('/api/v1/storage', { signal }),
    setEnabled: (enabled: boolean) => request<{ enabled: boolean }>('/api/v1/storage/settings', {
      method: 'PUT',
      body: JSON.stringify({ enabled }),
    }),
    preflight: (modelId: string, revision = 'main', signal?: AbortSignal, artifact?: string, targetDriveIds?: Record<string, string>) => request<StorageTransferPreflight>('/api/v1/storage/transfers/preflight', {
      method: 'POST',
      body: JSON.stringify({
        model_id: modelId,
        revision,
        artifact: artifact || undefined,
        target_drive_ids: targetDriveIds && Object.keys(targetDriveIds).length ? targetDriveIds : undefined,
      }),
      signal,
    }),
    transfer: (input: CreateStorageTransferInput) => request<StorageTransferResult>('/api/v1/storage/transfers', {
      method: 'POST',
      body: JSON.stringify(input),
    }),
    finishDownload: (nodeId: string, modelId: string, revision?: string, driveId?: string) => request<StorageTransferResult>(
      `/api/v1/storage/nodes/${encodeURIComponent(nodeId)}/models/${encodeURIComponent(modelId)}/download`,
      {
        method: 'POST',
        body: JSON.stringify({
          ...(revision ? { revision } : {}),
          ...(driveId && driveId !== 'default' ? { drive_id: driveId } : {}),
        }),
      },
      NO_REQUEST_TIMEOUT,
    ),
    pullModel: (nodeId: string, modelId: string, options?: { revision?: string; driveId?: string }) => request<StorageTransferResult>(
      `/api/v1/storage/nodes/${encodeURIComponent(nodeId)}/models/${encodeURIComponent(modelId)}/download`,
      {
        method: 'POST',
        body: JSON.stringify({
          revision: options?.revision || 'main',
          drive_id: options?.driveId || 'default',
          allow_fresh: true,
        }),
      },
      NO_REQUEST_TIMEOUT,
    ),
    disks: (nodeId: string, signal?: AbortSignal) => request<StorageNodeDisksResponse>(
      `/api/v1/storage/nodes/${encodeURIComponent(nodeId)}/disks`,
      { signal },
    ),
    addDrive: (nodeId: string, input: { label: string; path: string; id?: string }) => request<StorageNodeDisksResponse>(
      `/api/v1/storage/nodes/${encodeURIComponent(nodeId)}/drives`,
      {
        method: 'POST',
        body: JSON.stringify(input),
      },
    ),
    removeDrive: (nodeId: string, driveId: string) => request<StorageNodeDisksResponse>(
      `/api/v1/storage/nodes/${encodeURIComponent(nodeId)}/drives/${encodeURIComponent(driveId)}`,
      { method: 'DELETE' },
    ),
    preparationPreflight: (recipeId: string, nodeIds: string[], downloadNodeId?: string, targetDriveIds?: Record<string, string>) => request<RecipePreparationPlan>(`/api/v1/recipes/${encodeURIComponent(recipeId)}/prepare/preflight`, {
      method: 'POST',
      body: JSON.stringify({
        node_ids: nodeIds,
        download_node_id: downloadNodeId || undefined,
        target_drive_ids: targetDriveIds && Object.keys(targetDriveIds).length ? targetDriveIds : undefined,
      }),
    }),
    prepareRecipe: (recipeId: string, nodeIds: string[], downloadNodeId?: string, targetDriveIds?: Record<string, string>) => request<RecipePreparationResult>(`/api/v1/recipes/${encodeURIComponent(recipeId)}/prepare`, {
      method: 'POST',
      body: JSON.stringify({
        node_ids: nodeIds,
        download_node_id: downloadNodeId || undefined,
        target_drive_ids: targetDriveIds && Object.keys(targetDriveIds).length ? targetDriveIds : undefined,
      }),
    }, NO_REQUEST_TIMEOUT),
    preparationPreflightModel: (modelId: string, revision: string | undefined, nodeIds: string[], downloadNodeId?: string, artifact?: string, targetDriveIds?: Record<string, string>) => request<RecipePreparationPlan>('/api/v1/storage/preparations/preflight', {
      method: 'POST',
      body: JSON.stringify({
        model_id: modelId,
        revision: revision || undefined,
        node_ids: nodeIds,
        download_node_id: downloadNodeId || undefined,
        artifact: artifact || undefined,
        target_drive_ids: targetDriveIds && Object.keys(targetDriveIds).length ? targetDriveIds : undefined,
      }),
    }),
    prepareModel: (modelId: string, revision: string | undefined, nodeIds: string[], downloadNodeId?: string, artifact?: string, targetDriveIds?: Record<string, string>) => request<RecipePreparationResult>('/api/v1/storage/preparations', {
      method: 'POST',
      body: JSON.stringify({
        model_id: modelId,
        revision: revision || undefined,
        node_ids: nodeIds,
        download_node_id: downloadNodeId || undefined,
        artifact: artifact || undefined,
        target_drive_ids: targetDriveIds && Object.keys(targetDriveIds).length ? targetDriveIds : undefined,
      }),
    }, NO_REQUEST_TIMEOUT),
    cancel: (id: string) => request<StorageTransferJob | undefined>(`/api/v1/storage/transfers/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
    removeModel: (nodeId: string, modelId: string, driveId?: string) => request<void>(
      `/api/v1/storage/nodes/${encodeURIComponent(nodeId)}/models/${encodeURIComponent(modelId)}${driveId && driveId !== 'default' ? `?drive_id=${encodeURIComponent(driveId)}` : ''}`,
      { method: 'DELETE' },
      NO_REQUEST_TIMEOUT,
    ),
  },
  modelCache: {
    get: (signal?: AbortSignal) => request<ModelCacheState>('/api/v1/model-cache', { signal }),
  },
  usage: {
    get: (signal?: AbortSignal) => request<UsageSummary>('/api/token-stats', { signal }),
    sync: () => request<UsageSummary>('/api/token-stats/sync', { method: 'POST' }, NO_REQUEST_TIMEOUT),
    analysis: async (start = '', end = '', signal?: AbortSignal): Promise<UsageAnalysis> => {
      const query = queryString({ start, end })
      const [hourly, daily] = await Promise.all([
        request<UsageAnalysis['hourly']>(`/api/token-stats/hourly${query}`, { signal }),
        request<UsageAnalysis['daily']>(`/api/token-stats/daily${query}`, { signal }),
      ])
      return { hourly, daily }
    },
    reset: () => request<UsageSummary>('/api/token-stats/reset', { method: 'POST' }),
    updateAlias: (model: string, alias: string | null, merge_group?: string | null) =>
      request<void>('/api/token-stats/alias', {
        method: 'PUT',
        // An undefined merge_group is dropped from the JSON body, which tells
        // the backend to leave the stored merge group untouched.
        body: JSON.stringify({ model, alias, merge_group }),
      }),
    updatePricing: (deploymentId: string, pricing: {
      input_cost_per_1m: number | null
      cache_cost_per_1m: number | null
      output_cost_per_1m: number | null
    }) => request<void>(`/api/deployments/${encodeURIComponent(deploymentId)}/pricing`, {
      method: 'PUT',
      body: JSON.stringify(pricing),
    }),
    updateUsagePricing: (model: string, pricing: {
      input_cost_per_1m: number | null
      cache_cost_per_1m: number | null
      output_cost_per_1m: number | null
    }) => request<void>('/api/token-stats/pricing', {
      method: 'PUT',
      body: JSON.stringify({ model, ...pricing }),
    }),
    setRoute: (source: string, destination: string) =>
      request<void>('/api/token-stats/rules', {
        method: 'PUT',
        body: JSON.stringify({ source, destination }),
      }),
    deleteRoute: (source: string) => request<void>(
      `/api/token-stats/rules/${encodeURIComponent(source)}`,
      { method: 'DELETE' },
    ),
    erase: (model: string) => request<void>(
      `/api/token-stats/${encodeURIComponent(model)}`,
      { method: 'DELETE' },
    ),
  },
  inferenceRouting: {
    list: async (signal?: AbortSignal) => {
      const data = await request<{ items: InferenceRoutingRule[] }>(
        '/api/v1/inference-routing-rules', { signal },
      )
      return data.items
    },
    save: (rule: InferenceRoutingRule) =>
      request<InferenceRoutingRule>('/api/v1/inference-routing-rules', {
        method: 'PUT',
        body: JSON.stringify(rule),
      }),
    remove: (sourceIp: string, requestedModel: string) => {
      const query = new URLSearchParams({
        source_ip: sourceIp,
        requested_model: requestedModel,
      })
      return request<void>(`/api/v1/inference-routing-rules?${query}`, {
        method: 'DELETE',
      })
    },
  },
  modelRouting: {
    list: async (signal?: AbortSignal) => {
      // Listing enriches members through the same full deployment
      // inventory scan as the deployments endpoint, so it needs the same
      // extended deadline or the editors stay locked on slow clusters.
      const data = await request<{ items: ModelRoutingPolicy[] }>(
        '/api/v1/model-routing-policies', { signal }, DEPLOYMENTS_TIMEOUT_MS,
      )
      return data.items
    },
    save: (policy: ModelRoutingPolicyInput) =>
      request<ModelRoutingPolicy>('/api/v1/model-routing-policies', {
        method: 'PUT',
        body: JSON.stringify(policy),
      }),
    remove: (model: string) => request<void>(
      `/api/v1/model-routing-policies?${new URLSearchParams({ model })}`,
      { method: 'DELETE' },
    ),
  },
  settings: {
    get: (signal?: AbortSignal) => requestWithFallback<AppSettings>('/api/v1/settings', '/api/settings', { signal }),
    update: async (settings: AppSettings) => {
      try {
        return await request<AppSettings>('/api/v1/settings', { method: 'PUT', body: JSON.stringify(settings) })
      } catch (error) {
        if (!(error instanceof ApiError) || error.status !== 404) throw error
        return request<AppSettings>('/api/settings', { method: 'POST', body: JSON.stringify(settings) })
      }
    },
    clearHfToken: () => request<AppSettings>('/api/v1/settings/hf-token', { method: 'DELETE' }),
  },
  gateway: {
    // The OpenAI-compatible surface lists exactly the request ids the
    // gateway routes, so it is the source for default-model choices.
    models: (signal?: AbortSignal) => request<GatewayModelList>(
      '/v1/models', { signal }, DEPLOYMENTS_TIMEOUT_MS,
    ),
  },
  updates: {
    overview: (signal?: AbortSignal, refresh = false) => request<SystemUpdateOverview>(
      `/api/v1/system-update${refresh ? '?refresh=true' : ''}`, { signal }, SYSTEM_UPDATE_OVERVIEW_TIMEOUT_MS,
    ),
    start: (revision: string) => request<SystemUpdateJob>('/api/v1/system-update', {
      method: 'POST',
      body: JSON.stringify({ confirm: 'update-entire-cluster', revision }),
    }),
  },
  logs: {
    list: async (signal?: AbortSignal): Promise<LogEntry[]> => {
      const data = await requestWithFallback<LogEntry[] | { entries?: LogEntry[]; logs?: string[] }>(
        '/api/v1/logs',
        '/api/server-logs',
        { signal },
      )
      if (Array.isArray(data)) return data
      if (data.entries) return data.entries
      return (data.logs ?? []).map(normalizeLegacyLog)
    },
  },
  liveHistory: {
    get: (signal?: AbortSignal) => request<LiveHistorySnapshot>('/api/v1/live-history', { signal }),
    updateSettings: (settings: { enabled?: boolean; sample_seconds?: number }) => request<LiveHistorySnapshot>(
      '/api/v1/live-history/settings',
      { method: 'PUT', body: JSON.stringify(settings) },
    ),
  },
}
