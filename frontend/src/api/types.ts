export type RuntimeKind = 'vllm' | 'llama.cpp' | 'sglang' | 'laya' | 'tensorfold' | 'ninfer' | 'strata'
export type DeploymentStatus = 'registered' | 'launching' | 'running' | 'ready' | 'starting' | 'stopping' | 'stopped' | 'saved' | 'degraded' | 'error' | 'unknown'

export interface RuntimeCompatibility {
  runtime: RuntimeKind
  supported: boolean
  reason?: string
}

export interface BenchmarkHardware {
  hardware_class: 'dgx-spark' | 'workstation' | 'mixed' | 'unknown'
  architecture: string
  gpu_count: number | null
  gpus: Array<{ model: string; memory_mib: number | null }>
}

export interface BenchmarkHardwareIdentity {
  hardware_key?: string
  hardware_label?: string
  hardware?: BenchmarkHardware
}

export interface BenchmarkAggregate extends BenchmarkHardwareIdentity {
  model_id: string
  quantization: string
  tensor_parallel_size: number
  prompt_tokens_bucket: number
  inference_tokens_per_second: number
  sample_count: number
  unique_cluster_count: number
  parameter_count?: number | null
  weight_size_bytes?: number | null
}

export interface CommunityEvidencePolicy {
  minimum_samples: number
  exact_match_dimensions: Array<'model_id' | 'quantization' | 'tensor_parallel_size' | 'prompt_tokens_bucket' | 'hardware_key'>
  metric: 'inference_tokens_per_second'
}

export interface CommunityAggregatesResponse {
  items: BenchmarkAggregate[]
  availability: 'available' | 'local' | 'not_configured' | 'ok' | 'unavailable'
  evidence_policy: CommunityEvidencePolicy
}

export interface CatalogModel {
  id: string
  author?: string
  name?: string
  revision?: string
  downloads?: number
  likes?: number
  parameter_count?: number | null
  weight_size_bytes?: number | null
  // Compiled .ninfer artifact size: what NInfer actually loads, distinct
  // from the source-format weights other runtimes estimate.
  ninfer_weight_size_bytes?: number | null
  weight_size_source?: 'safetensors' | 'gguf' | 'tree' | null
  tags?: string[]
  runtime_compatibility?: RuntimeCompatibility[]
  local_deployment_ids?: string[]
  community?: BenchmarkAggregate | null
  quantizations?: Array<{
    name: string
    files: Array<{ filename: string; size_bytes?: number | null }>
    weight_size_bytes?: number | null
    artifacts?: Array<{
      filename: string
      files: Array<{ filename: string; size_bytes?: number | null }>
      weight_size_bytes?: number | null
      sharded?: boolean
    }>
  }>
}

export interface CatalogResponse {
  items: CatalogModel[]
  total?: number
  next_cursor?: string | null
}

export interface RuntimeFileMount {
  source: string
  target: string
}

export interface DeploymentSettings {
  sg_cpu_affinity?: string
  node_ids?: string[]
  image?: string
  context_length?: number
  tensor_parallel_size?: number
  instances?: number
  data_parallel_size?: number
  pipeline_parallel_size?: number
  gpu_layers?: number
  parallel_slots?: number
  max_concurrency?: number
  max_running_requests?: number
  // Laya decision runtime: the torch device to load on (cuda, cuda:1, mps, cpu)
  // and the alias reported by /v1/models in place of the repository id.
  device?: string
  served_model?: string
  gpu_split?: string
  quantization?: string
  artifact?: string
  dtype?: string
  gpu_memory_utilization?: number
  environment?: Record<string, string>
  runtime_file_mounts?: RuntimeFileMount[]
  port?: number
  extra_args?: string[]
}

// One independent engine group of a grouped-sharded deployment.
export interface DeploymentInstance {
  node_ids?: string[]
  // Current node inventory confirms a live container in this group.
  has_live_containers?: boolean
  instance_id: number
  status: string
  desired_state: 'running' | 'stopped'
  node_names: string[]
}

export interface DeploymentReplica {
  node_id: string
  node_name: string
  rank: number
  status: string
  desired_state: 'running' | 'stopped'
  online: boolean
  available: boolean
}

export interface Deployment {
  id: string
  alias: string
  model_id: string
  served_model?: string
  served_models?: string[]
  model_revision?: string
  runtime: RuntimeKind
  status: DeploymentStatus
  managed: boolean
  promotable?: boolean
  controllable?: boolean
  logs_available?: boolean
  removable?: boolean
  endpoint_url?: string
  runtime_version?: string
  image?: string
  environment?: Record<string, string>
  settings: DeploymentSettings
  deployment_mode?: string
  instances?: DeploymentInstance[]
  replicas?: DeploymentReplica[]
  required_node_count?: number
  // Nodes one more engine group of a tensor-parallel deployment occupies.
  instance_node_count?: number
  parallel_rank_count?: number
  flexible_node_count?: boolean
  single_host_topology_replayable?: boolean
  distributed_host_topology_replayable?: boolean
  last_error?: string
  // Soft overlap notices returned by an action (a request id another live
  // deployment also serves); the launch still proceeds.
  selector_warnings?: string[]
  created_at?: string
  updated_at?: string
  last_deployed_at?: string | number
  node_ids?: string[]
  selected_nodes?: NodeSummary[]
  // Authoritative runtime reservations; an empty array means no nodes are held.
  occupied_node_ids?: string[]
  desired_state?: 'running' | 'stopped'
  launch_phase?: string
  launch_message?: string
  last_used_at?: number | null
  has_start_hook?: boolean
  has_stop_hook?: boolean
  has_settings_env_file?: boolean
  direct_start?: boolean
}

export interface DeploymentLogMember {
  node_id: string
  node_name?: string
  rank?: number
  container_name?: string
  status?: string
  logs: string
  error?: string | null
}

export interface DeploymentLogsResponse {
  logs: string
  members?: DeploymentLogMember[]
}

export interface DeploymentLaunchControls {
  context_window?: number | null
  max_concurrency?: number | null
  served_model_name?: string | null
  tensor_parallel_size?: number | null
  pipeline_parallel_size?: number | null
  kv_cache_dtype?: string | null
  thinking_mode?: string | null
  speculative_method?: string | null
  draft_sample_method?: string | null
  dspark_num_speculative_tokens?: number | null
  max_cudagraph_capture_size?: number | null
  max_num_batched_tokens?: number | null
  sg_speculative_num_draft_tokens?: number | null
  sg_cuda_graph_max_bs?: number | null
  sg_chunked_prefill_size?: number | null
}

// One KEY=VALUE line of a hook-backed deployment's settings env file.
export interface DeploymentEnvEntry {
  key: string
  value: string | null
  enabled: boolean
  line: number
  redacted?: boolean
}

export interface DeploymentSettingsEnv {
  /** Display name (basename) of the env file; the absolute path stays server-side. */
  name: string
  mtime?: number
  entries?: DeploymentEnvEntry[]
  field_mapping?: Record<string, string>
  error?: string
}

export interface DeploymentDetail extends Deployment {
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
  image?: string
}

// One env-file edit. Existing rows are line-addressed so duplicate keys
// apply to the exact row shown; rows added in the UI have no line yet.
export interface EnvFileEnvironmentOp {
  key: string
  line?: number
  value: string | null | { value: string | null; enabled: boolean }
}

export type EnvFileEnvironmentUpdate = EnvFileEnvironmentOp[]

// Save contract for hook-backed env-file cards (edit_mode === 'env-file').
export interface EnvFileDeploymentUpdateInput {
  launch_controls?: DeploymentLaunchControls
  gpu_memory_utilization?: number | null
  served_model_name?: string
  environment?: EnvFileEnvironmentUpdate
  env_file_mtime?: number
}

export interface DeploymentUpdateInput {
  runtime_file_mounts?: RuntimeFileMount[]
  model?: string
  extra_args?: string[]
  command_flags?: string
  environment?: Record<string, string>
  launch_controls: DeploymentLaunchControls
  gpu_memory_utilization?: number | null
  gpu_memory_gb?: number | null
  sg_tp_size?: number | null
  sg_cpu_affinity?: string | null
  sg_mem_fraction?: number | null
}

export interface RuntimeFlagsPreview {
  flags: string[]
  command_flags: string
  environment: Record<string, string>
}

// Editable fields of a saved deployment bookmark (before its first launch).
export interface SavedDeploymentUpdateInput {
  sg_cpu_affinity?: string | null
  alias?: string
  image?: string | null
  context_length?: number | null
  tensor_parallel_size?: number | null
  instances?: number | null
  parallel_slots?: number | null
  gpu_layers?: number | null
  quantization?: string | null
  artifact?: string | null
  extra_args?: string[]
  environment?: Record<string, string>
  runtime_file_mounts?: RuntimeFileMount[]
  gpu_memory_utilization?: number | null
  node_ids?: string[]
  deployment_mode?: 'single' | 'replicated' | 'sharded' | 'grouped_sharded' | null
}

export interface CreateDeploymentInput {
  alias: string
  model_id: string
  runtime: RuntimeKind
  endpoint_url?: string
  api_key?: string
  managed: boolean
  settings: DeploymentSettings
  node_ids?: string[]
  deployment_mode?: 'single' | 'replicated' | 'sharded' | 'grouped_sharded'
}

export interface NodeSummary {
  id: string
  name: string
  local?: boolean
}

export interface NodeInventoryItem extends NodeSummary {
  online?: boolean
  hidden_from_dashboard?: boolean
  docker_ready?: boolean
  status_message?: string | null
  fabric_ready?: boolean
  selectable?: boolean
  // Rename results only: whether the new name reached the node itself
  // ("pending" means an offline worker still answers with its old name).
  name_sync?: 'local' | 'synchronized' | 'pending'
  stats?: SystemStats
  disk?: { total?: number; total_bytes?: number; free?: number; free_bytes?: number }
}

export interface RouterOSPresenceNode {
  node_id: string
  node_name: string
  online: boolean
  detected: boolean
  configured: boolean
  discovery?: RouterOSDiscoveryCandidate[]
  discovery_error?: string
}

export interface RouterOSPresence {
  detected: boolean
  gateway_node_id?: string | null
  nodes: RouterOSPresenceNode[]
}

export interface RouterOSDiscoveryCandidate {
  address: string
  identity?: string
  platform?: string
  version?: string
  board?: string
  mac?: string
}

export interface RouterOSHealthItem {
  name: string
  value: unknown
  type?: string
}

export interface RouterOSConfigurationCheck {
  id: string
  label: string
  status: 'passed' | 'warning' | 'failed'
  detail: string
}

export interface RouterOSNetworkSummary {
  rx_bits_per_second: number
  tx_bits_per_second: number
  active_interfaces: number
  total_interfaces: number
}

export interface RouterOSNodeOverview extends RouterOSPresenceNode {
  connected: boolean
  discovery?: RouterOSDiscoveryCandidate[]
  base_url?: string
  username?: string
  verify_tls?: boolean
  error?: string
  device?: Record<string, unknown>
  health: RouterOSHealthItem[] | null
  fan_settings?: Record<string, unknown> | null
  fan_capabilities?: string[] | null
  interfaces: Array<Record<string, unknown>>
  network: RouterOSNetworkSummary
  configuration_checks: RouterOSConfigurationCheck[]
}

export interface RouterOSOverview {
  detected: boolean
  gateway_node_id?: string | null
  nodes: RouterOSPresenceNode[]
  gateway?: RouterOSNodeOverview | null
}

export interface RouterOSConnectionInput {
  base_url: string
  username: string
  password: string
  verify_tls: boolean
}

export type FanControlMode = 'curve' | 'pid' | 'hysteresis' | 'manual'

export interface FanCurveSettings {
  curve_points: number[][]
  curve_min_temp: number
  curve_max_temp: number
  min_floor_pct: number
}

export interface FanPidSettings {
  setpoint: number
  kp: number
  ki: number
  kd: number
  min_floor_pct: number
}

export interface FanHysteresisSettings {
  hyst_on_temp: number
  hyst_off_temp: number
}

export interface FanManualSettings {
  manual_duty_pct: number
}

export interface FanControlSettings {
  mode: FanControlMode
  settings: {
    curve: FanCurveSettings
    pid: FanPidSettings
    hysteresis: FanHysteresisSettings
    manual: FanManualSettings
  }
}

export interface FanSettingsUpdateResult {
  node_id: string
  mode: FanControlMode
  previous_mode: FanControlMode
  active_settings: FanCurveSettings | FanPidSettings | FanHysteresisSettings | FanManualSettings
}

export interface FanControlState {
  rpm?: number | null
  duty_byte?: number | null
  duty_pct?: number | null
  temp?: number | null
  local_temp?: number | null
  temperature_override?: Record<string, unknown> | null
  temperature_override_active?: boolean
  mode: FanControlMode
  active_settings?: Record<string, unknown>
  status?: string | null
  max_speed: boolean
  ts: number
}

export interface FanControlNode {
  node_id: string
  node_name: string
  local: boolean
  fan: FanControlState
  settings: FanControlSettings
}

export interface FanControlOverview {
  available: boolean
  nodes: FanControlNode[]
}

export interface FanMaxSpeedResult {
  node_id: string
  enabled: boolean
}

export interface RenameNodeInput {
  name: string
}

export interface OnboardingStatus {
  role: 'controller' | 'worker'
  node: { id: string; name: string; port: number; access_urls: string[] }
  controller_url?: string
  controller_node_id?: string
  controller_reachable: boolean
  join_code?: string
  instructions?: string[]
}

export interface JoinClusterInput {
  controller_url: string
  join_code: string
  advertise_url: string
  name: string
}

export type ControllerTransferPhase =
  | 'idle'
  | 'preflight'
  | 'bundling'
  | 'staging'
  | 'promoting'
  | 'rebinding'
  | 'demoting'
  | 'promoted'
  | 'completing'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'recovery_required'

export interface ControllerTransferNodeState {
  id: string
  name?: string | null
  status?: 'pending' | 'rebound' | 'failed' | 'skipped' | 'online'
  online?: boolean
  message?: string | null
  error?: string | null
}

export interface ControllerTransferStatus {
  active: boolean
  phase: ControllerTransferPhase
  incoming?: boolean
  committed?: boolean
  message?: string | null
  error?: string | null
  target_node_id?: string | null
  target_name?: string | null
  target_url?: string | null
  controller_url?: string | null
  old_controller_name?: string | null
  nodes?: ControllerTransferNodeState[]
  warnings?: string[]
  confirmation?: string
  capability?: string
  started_at?: number | null
  completed_at?: number | null
}

export interface ControllerTransferPreflight {
  ok: boolean
  blockers: string[]
  warnings: string[]
  target_node_id: string
  target_name?: string | null
  estimated_bytes?: number
}

export interface BenchmarkSample extends BenchmarkHardwareIdentity {
  id: string
  deployment_id?: string
  model_id: string
  model_revision?: string
  runtime: RuntimeKind
  quantization?: string
  hardware_class?: string
  input_tokens?: number
  output_tokens?: number
  latency_ms: number
  ttft_ms?: number | null
  tokens_per_second?: number | null
  cold_start?: boolean
  upload_eligible?: boolean
  sync_state?: 'local' | 'pending' | 'synced' | 'failed' | 'waiting_for_account'
  created_at: string
  sample_count?: number
}

export interface BenchmarkModelSummary extends BenchmarkHardwareIdentity {
  model_id: string
  run_count: number
  best_prompt_tokens_per_second: number
  best_generation_tokens_per_second: number
  context_windows: number[]
  tensor_parallel_sizes: number[]
  latest_at: string
}

export interface BenchmarkSeriesPoint extends BenchmarkHardwareIdentity {
  context_window_size: number
  concurrency: 1 | 2 | 5 | 10
  tensor_parallel_size: number
  prompt_tokens_per_second: number
  generation_tokens_per_second: number
  sample_count: number
}

export interface BenchmarkModelDetail {
  model_id: string
  points: BenchmarkSeriesPoint[]
}

export interface TemperatureRunSample {
  elapsed_seconds: number
  cpu_temp_c?: number | null
  gpu_temp_c?: number | null
}

export interface TemperatureRun {
  id: string
  name: string
  node_id: string
  node_name?: string
  status: 'armed' | 'recording' | 'complete' | 'cancelled' | 'interrupted'
  armed_at?: number
  started_at?: number | null
  stopped_at?: number | null
  target_temp_c: number
  trigger_margin_pct: number
  trigger_temp_c: number
  sample_count: number
  duration_seconds: number
  last_error?: string
  interruption_reason?: string
  // Present only on the single-run endpoint.
  samples?: TemperatureRunSample[]
}

export interface TemperatureRunsState {
  sample_interval_seconds?: number
  active_run_id: string | null
  runs: TemperatureRun[]
}

export interface DevicePairing {
  status: 'paired' | 'not_paired'
  sub?: string
  email?: string
}

export interface CommunityClusterSync {
  applied: string[]
  conflicts: { node: string; email?: string }[]
  errors: string[]
}

export interface CommunityPairResponse {
  pairing: DevicePairing
  cluster?: CommunityClusterSync
}

export interface CommunityAuthConfig {
  idp_endpoint: string
  client_id: string
}

export interface CommunitySession {
  status: 'signed-in' | 'signed-out' | 'reauth-required'
  email?: string
  token_invalid?: boolean
}

export interface SyncStatus {
  sharing_enabled: boolean
  account_paired: boolean
  /** The stored refresh token was rejected; the account must sign in again. */
  token_invalid: boolean
  upload_configured: boolean
  pending_count: number
  synced_count: number
  failed_count: number
  last_sync_at?: string | null
  last_error?: string | null
  /** Joined nodes that did not apply the latest consent change. */
  cluster_errors?: string[]
}

export interface ContainerImage {
  id: string
  repository?: string
  tag?: string
  size?: number
  created_at?: string
  runtimes?: RuntimeKind[]
  in_use?: boolean
  tags?: string[]
  created?: string
  is_vllm?: boolean
  node_ids?: string[]
  selected_nodes?: NodeSummary[]
}

export interface PatchBuild {
  persistence_warning?: string
  id: string
  base_image: string
  image: string
  created_at: string
  status: 'queued' | 'building' | 'succeeded' | 'failed'
  files: Array<{ target: string; sha256: string }>
  nodes: Array<{ node_id: string; node_name: string; status: 'queued' | 'building' | 'succeeded' | 'failed'; logs: string[]; error?: string; image_id?: string; base_id?: string; base_identity?: string }>
  error?: string
}

export interface CreatePatchBuildInput {
  base_image: string
  image: string
  files: Array<{ target: string; content: string }>
  node_ids: string[]
}

export interface ImagePullResult {
  ok: boolean
  image: string
  node_ids: string[]
  selected_nodes?: NodeSummary[]
  results?: Array<{ node_id: string; node_name: string; ok: boolean; error?: string }>
}

export interface AppSettings {
  max_concurrent_prompt_processing?: number
  theme?: 'system' | 'light' | 'dark'
  /** Record trailing throughput history for the History panel. */
  history_enabled?: boolean
  /** History sampling cadence in seconds, between 1 and 30. */
  history_sample_seconds?: number
  // Retained for backward compatibility with settings saved before these
  // controls were removed from the Settings page.
  default_runtime?: RuntimeKind
  default_context_length?: number
  vllm_image?: string
  hf_token?: string
  hf_token_configured?: boolean
  /** Cluster-wide internet download cap in megabits per second; 0 = unlimited. */
  max_download_bandwidth_mbps?: number
  /** Request id served when an API call asks for the reserved "default" model. */
  default_model?: string
  telemetry_interval_seconds?: number
  /** Friendly names for client addresses, keyed by canonical IP string. */
  ip_aliases?: Record<string, string>
  [key: string]: unknown
}

/** One entry in the gateway's OpenAI-compatible /v1/models listing. */
export interface GatewayModelEntry {
  id: string
  object?: string
  owned_by?: string
  runtime?: string
  deployment_id?: string
  /** Set on the reserved "default" alias entry: the id it routes to. */
  alias_of?: string
  type?: string
}

export interface GatewayModelList {
  object: string
  data: GatewayModelEntry[]
}

export interface SystemUpdateRelease {
  tag: string
  revision?: string
  name: string
  url?: string
  published_at?: string
  prerelease?: boolean
}

export interface SystemUpdateNode {
  id: string
  name: string
  local: boolean
  online: boolean
  current_revision?: string
  commits_behind?: number | null
  phase?: string
  error?: string
  blockers: string[]
}

export interface SystemUpdateJob {
  id: string
  active: boolean
  phase: string
  message?: string
  error?: string
  target_branch: 'main'
  target_revision: string
  nodes: SystemUpdateNode[]
}

export interface SystemUpdateOverview {
  repository: string
  current_revision?: string
  target?: {
    branch: 'main'
    revision: string
    url?: string
  } | null
  up_to_date?: boolean
  can_update: boolean
  blockers: string[]
  nodes: SystemUpdateNode[]
  job?: SystemUpdateJob | null
}

export interface LogEntry {
  details?: Record<string, unknown>
  event?: 'launched' | 'stopped' | 'crashed'
  timestamp?: string
  level?: string
  source?: string
  message: string
}

export interface ChatTextContentPart {
  type: 'text'
  text: string
}

export interface ChatImageContentPart {
  type: 'image_url'
  image_url: {
    url: string
    detail?: 'auto' | 'low' | 'high'
  }
}

export interface ChatVideoContentPart {
  type: 'video_url'
  video_url: {
    url: string
  }
}

export type ChatMessageContent = string | Array<ChatTextContentPart | ChatImageContentPart | ChatVideoContentPart>

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: ChatMessageContent
}

export interface ChatResponseMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

export interface ChatCompletionResponse {
  choices: Array<{ message: ChatResponseMessage }>
  usage?: ChatUsage
}

export interface ChatUsage {
  prompt_tokens?: number
  completion_tokens?: number
  total_tokens?: number
  prompt_tokens_details?: { cached_tokens?: number }
}

export interface ChatResponseMetrics {
  prompt_tokens_per_second?: number
  ttft_ms?: number
  output_tokens_per_second?: number
  prompt_tokens?: number
  completion_tokens?: number
}

export interface ChatStreamUpdate {
  content?: string
  reasoning?: string
  metrics?: ChatResponseMetrics
}

export interface ChatStreamResult {
  message: ChatResponseMessage
  reasoning: string
  usage?: ChatUsage
  metrics: ChatResponseMetrics
}

export interface GpuStats {
  /** Discovery failures may contain only an error, before any GPU is identified. */
  index?: number
  name?: string
  util?: number | null
  mem_used_mib?: number | null
  mem_total_mib?: number | null
  temp?: number | null
  error?: string
}

export interface NicStats {
  /** Card label from its PCI identity, e.g. 'NVIDIA ConnectX-7'. */
  name?: string
  temp?: number | null
}

export interface ActiveRequestStats {
  connections: number
  caller_ips?: Record<string, number>
  queued?: number
  decoded_tokens?: number
  thinking_tok_s?: number
  output_tok_s?: number
  pp_tok_s?: number | null
  /** Uncached prompt tokens divided by engine time to first token, including scheduling. */
  pp_rate_source?: 'runtime_ttft'
  /** Total engine time to first token for the measured cohort. */
  pp_sample_seconds?: number
  admission_limit?: number
  /** Live sessions whose trailing window shows generated output tokens. */
  output_sessions?: number
  /** Live sessions currently emitting reasoning tokens only. */
  thinking_sessions?: number
  /** Live sessions held with no token emitted yet, i.e. still prefilling. */
  prefill_sessions?: number
  /** Longest time any of those prefilling sessions has been held, in seconds. */
  prefill_seconds?: number | null
}

export interface ActiveRequestGroupStats extends ActiveRequestStats {
  group_id: string
  model: string
  deployment_id: string | null
  instance_id: number | null
  node_names: string[]
}

export interface SystemStats {
  cpu_pct?: number | null
  cpu_logical_count?: number | null
  cpu_temp_c?: number | null
  cpu_model?: string | null
  mem?: { total?: number; used?: number; available?: number; pct?: number }
  gpus?: GpuStats[]
  /** Network cards with a detected temperature sensor; empty when none found. */
  nics?: NicStats[]
  active_requests?: Record<string, ActiveRequestStats>
  active_request_groups?: Record<string, ActiveRequestGroupStats>
  ts?: number
}

export interface AdmissionStats {
  model?: string
  group_id?: string
  deployment_id?: string | null
  instance_id?: number | null
  node_names?: string[]
  limit?: number | null
  effective_limit?: number
  running: number
  queued: number
  oldest_wait_seconds?: number
}

export interface DashboardData {
  stats: SystemStats
  admission: Record<string, AdmissionStats>
  deployments: Deployment[]
  sync: SyncStatus
  nodes: NodeInventoryItem[]
}

export interface StorageModel {
  model_id: string
  size_bytes: number
  // Distinct on-disk bytes reached by following symlinks (deduplicated by
  // device/inode). A symlink facade over weights stored elsewhere reports
  // only link bytes in size_bytes; this is the real payload size. Absent on
  // agents that predate the field.
  resolved_size_bytes?: number
  // Portion of resolved_size_bytes that sits on the cache mount's own
  // filesystem, deduplicated node-wide so repositories sharing one payload
  // charge the capacity bar once. Used by the capacity bar, which is measured
  // on that mount.
  cache_mount_size_bytes?: number
  symlink_file_count?: number
  dangling_file_count?: number
  // Regular (non-link) file entries in the cache. A repository with both
  // plain files and escaping links is a mixed cache: deleting it removes the
  // local files as well as the links.
  plain_file_count?: number
  // True when any cache entry resolves outside the repository directory, so
  // the payload is not contained in the cache (and not transferable).
  linked_outside_cache?: boolean
  // True when measuring a linked external tree hit the traversal cap: the
  // resolved and cache-mount sizes are lower bounds, not exact payload sizes.
  resolved_size_truncated?: boolean
  // Best-effort full repository or selected-artifact size for partial caches,
  // looked up from the Hugging Face tree API. Absent when lookup failed.
  expected_size_bytes?: number
  partial?: boolean
  has_partial_download?: boolean
  partial_size_bytes?: number
  last_modified?: string
  revision?: string
  revisions?: string[]
  file_count?: number
  // Repo-relative file names cached per snapshot revision (commit sha).
  // The UI compares the revision a model listing resolved to before marking
  // quantizations or artifacts as already downloaded.
  snapshot_files?: Record<string, string[]>
  // Quantization markers inferred from cached artifact filenames.
  quantizations?: string[]
  // Exact files selected for a partial snapshot. Older cache markers may
  // report the already-cached subset instead.
  selective_files_by_revision?: Record<string, string[]>
  revision_refs?: Record<string, string>
  source?: string
  externally_managed?: boolean
  transferable?: boolean
  deletable?: boolean
  drive_id?: string
  drive_label?: string
  drive_ids?: string[]
}

export interface StorageDrive {
  id: string
  label: string
  is_primary?: boolean
  total_size?: number | null
  free_size?: number | null
  models: StorageModel[]
}

export interface StorageDriveConfig {
  id: string
  label: string
  path: string
  is_primary?: boolean
  free_size?: number | null
  total_size?: number | null
}

export interface StorageDiskCandidate {
  mountpoint: string
  device: string
  fstype: string
  label: string
  total_bytes: number
  free_bytes: number
  used_bytes: number
  suggested_cache_path: string
  configured_drive_ids: string[]
}

export interface StorageNodeDisksResponse {
  node_id: string
  disks: StorageDiskCandidate[]
  drives: StorageDriveConfig[]
}

export interface StorageNode {
  id: string
  name: string
  online: boolean
  hidden_from_dashboard?: boolean
  multi_drive_capable?: boolean
  total_size?: number | null
  cache_free_size?: number | null
  free_size?: number | null
  models: StorageModel[]
  drives?: StorageDrive[]
}

export interface StorageTransferJob {
  id: string
  model_id: string
  source_node_id: string
  source_node_name: string
  source_drive_id?: string
  source_drive_label?: string
  target_node_id: string
  target_node_name: string
  target_drive_id?: string
  target_drive_label?: string
  transfer_mode?: 'copy' | 'move'
  is_local_transfer?: boolean
  status: string
  kind?: 'download' | 'transfer'
  // Running downloads require a node agent that can stop its managed writer.
  download_cancelable?: boolean
  revision?: string
  // File-scoped downloads (a selected GGUF quantization) name their exact
  // repository file set instead of pulling the whole repository.
  selected_files?: string[] | null
  depends_on_job_id?: string | null
  workflow_id?: string | null
  workflow_node_ids?: string[]
  bytes_total: number
  bytes_transferred: number
  bytes_per_second?: number | null
  progress?: number
  // Receiver-owned post-copy stage. It remains active until the cache is safe
  // to use, even when bytes_transferred has reached bytes_total.
  phase?: string | null
  phase_started_at?: string | number | null
  created_at: string | number
  started_at?: string | number
  completed_at?: string | number
  error?: string
}

export interface StorageState {
  enabled: boolean
  nodes: StorageNode[]
  jobs: StorageTransferJob[]
  instructions: string[]
}

export interface StoragePreflightDrive {
  id: string
  label: string
  is_primary?: boolean
  free_bytes?: number | null
  total_bytes?: number | null
  has_required_weights?: boolean
  has_model_cache?: boolean
  has_partial_model_cache?: boolean
  eligible: boolean
  reason?: string | null
  download_eligible?: boolean
  download_reason?: string | null
  download_required_free_bytes?: number | null
  transfer_after_download_eligible?: boolean
  transfer_after_download_reason?: string | null
}

export interface StorageTransferPreflightTarget {
  node_id: string
  node_name: string
  drive_id?: string
  drive_label?: string
  recommended_drive_id?: string
  drives?: StoragePreflightDrive[]
  eligible: boolean
  reason?: string | null
  free_bytes?: number | null
  required_free_bytes?: number | null
  active_job_id?: string | null
  active_job_status?: string | null
  active_job_kind?: string | null
  has_preparation_conflict?: boolean
  preparation_conflict_reason?: string | null
  has_required_weights?: boolean
  has_model_cache?: boolean
  download_eligible?: boolean
  download_reason?: string | null
  download_required_free_bytes?: number | null
  transfer_after_download_eligible?: boolean
  transfer_after_download_reason?: string | null
  transfer_after_download_required_free_bytes?: number | null
}

export interface StorageTransferPreflight {
  enabled: boolean
  model_id: string
  revision: string
  resolved_revision?: string | null
  source?: { node_id: string; node_name: string; size_bytes: number } | null
  sources?: { node_id: string; node_name: string; size_bytes: number }[]
  download?: { size_bytes: number; required_free_bytes: number } | null
  download_error?: string | null
  targets: StorageTransferPreflightTarget[]
  staging_reserve_bytes: number
}

export interface RecipePreparationPlan extends StorageTransferPreflight {
  node_ids: string[]
  // The model is a host directory mounted on each node, not Hub cache data.
  path_backed?: boolean
  eligible: boolean
  action: 'ready' | 'transfer' | 'download'
  download_node_id?: string | null
  download_node_ids?: string[]
  transfer_target_node_ids: string[]
  reason?: string | null
}

export interface StorageTransferResult {
  job_ids: string[]
  jobs: StorageTransferJob[]
  artifact_pull?: {
    model_id: string
    artifact: string
    files: string[]
    node_ids: string[]
    download_node_id: string
    status: string
  } | null
  resumed_files?: string[]
  resume_in_progress?: boolean
  resolved_revision?: string
}

export interface RecipePreparationResult extends StorageTransferResult {
  workflow_id?: string | null
  plan?: RecipePreparationPlan
}

export interface ModelCacheState {
  nodes: StorageNode[]
}

export interface SavedConfiguration {
  id: string
  name: string
  model: string
  engine: 'vllm' | 'sglang'
  image?: string | null
  extra_args_count?: number
  gpu_memory_utilization?: number | null
  gpu_memory_gb?: number | null
  sg_tp_size?: number | null
  sg_context_length?: number | null
  sg_max_running_requests?: number | null
  sg_cpu_affinity?: string | null
  sg_mem_fraction?: number | null
  sg_image?: string | null
  deployment_mode: string
  required_node_count: number
  tensor_parallel_size: number
  pipeline_parallel_size: number
  model_revision?: string | null
  node_ids: string[]
  supported?: boolean
  error?: string
  launch?: { phase?: string; image?: string }
}

export interface LaunchControls {
  context_window?: number | null
  max_concurrency?: number | null
  kv_cache_dtype?: string | null
  thinking_mode?: string | null
  speculative_method?: string | null
  draft_sample_method?: string | null
  dspark_num_speculative_tokens?: number | null
  max_cudagraph_capture_size?: number | null
  max_num_batched_tokens?: number | null
  sg_speculative_num_draft_tokens?: number | null
  sg_cuda_graph_max_bs?: number | null
  sg_chunked_prefill_size?: number | null
}

export interface SavedConfigurationDetail extends SavedConfiguration {
  extra_args: string[]
  launch_controls: LaunchControls
}

export interface RecipeUpdateInput {
  name?: string
  extra_args?: string[]
  launch_controls?: LaunchControls
  gpu_memory_utilization?: number | null
  gpu_memory_gb?: number | null
  sg_tp_size?: number | null
  sg_context_length?: number | null
  sg_max_running_requests?: number | null
  sg_cpu_affinity?: string | null
  sg_mem_fraction?: number | null
  sg_image?: string | null
}

export interface CreateStorageTransferInput {
  model_id: string
  source_node_id: string
  source_drive_id?: string
  target_node_ids?: string[]
  target_drive_id?: string
  target_drive_ids?: Record<string, string>
  targets?: Array<{ node_id: string; drive_id?: string }>
  mode?: 'copy' | 'move'
  revision?: string
}

export interface UsageCounters {
  input: number
  output: number
  cached: number
  requests: number
  input_miss?: number
  measured_cached?: number
  estimated_cached?: number
  gen_tokens?: number
  gen_time_s?: number
  decode_time_s?: number
}

export interface UsageMember {
  model: string
  alias?: string | null
  merge_group?: string | null
  routed_to?: string | null
  deployment_id?: string | null
  pricing?: UsagePricing | null
  /** Usage identity the pricing applies to when no deployment owns it. */
  pricing_model?: string | null
}

export interface UsagePricing {
  input_cost_per_1m: number | null
  cache_cost_per_1m: number | null
  output_cost_per_1m: number | null
}

export interface UsageGroup {
  key: string
  label: string
  merge_group?: string | null
  route_target?: string | null
  models: string[]
  members: UsageMember[]
  stats: UsageCounters
  speed?: {
    tokens?: number
    active_time_s?: number
    tok_s?: number | null
    legacy?: boolean
  }
  total_cost: number
  cost_estimated?: boolean
}

export interface UsageSummary {
  models: Record<string, UsageCounters>
  groups: UsageGroup[]
  total: UsageCounters
  routing_rules?: Record<string, string>
  merge_groups?: Record<string, string>
}

export interface InferenceRoutingRule {
  source_ip: string
  requested_model: string
  enabled: boolean
  deployment_id: string
  instance_id: number | null
  node_ids: string[]
}

// Priority + concurrency-overflow routing for a request id several live
// deployments share. Member order is the routing priority: requests fill
// each member up to max_concurrency (null = unlimited) before overflowing
// to the next instance.
export interface ModelRoutingMember {
  deployment_id: string
  alias: string
  runtime?: string | null
  status: string
  node_names: string[]
  live: boolean
  inflight: number
  max_concurrency: number | null
}

export interface ModelRoutingPolicy {
  model: string
  members: ModelRoutingMember[]
  updated_at?: string | null
}

export interface ModelRoutingPolicyInput {
  model: string
  members: Array<{ deployment_id: string; max_concurrency: number | null }>
}

export interface HourlyUsagePoint {
  hour: string
  input: number
  output: number
  cached: number
  requests: number
}

export interface DailyUsagePoint {
  date: string
  input: number
  output: number
  cached: number
  requests: number
  models?: Record<string, UsageCounters>
}

export interface UsageAnalysis {
  hourly: HourlyUsagePoint[]
  daily: DailyUsagePoint[]
}

export interface BenchmarkRunnerStatus {
  installed: boolean
  version?: string | null
  launch_mode?: 'path' | 'python_module' | null
  path_on_host: boolean
  active_run_id?: string | null
}

export interface BenchmarkRunnerModel {
  id: string
  label: string
  runtime?: string
  deployment_id?: string | null
  model: string
  quantization?: string | null
  base_url: string
}

export interface BenchmarkRunnerRunConfig {
  model_id: string
  prompt_sizes: number[]
  response_sizes: number[]
  concurrency_levels: number[]
  context_depths: number[]
  runs: number
  warmup_runs: number
  enable_prefix_caching?: boolean
  exact_tg: boolean
}

export interface BenchmarkRunnerRunProgress {
  requests_done: number
  requests_failed: number
  log_lines?: string[]
  current?: {
    prompt_size?: number
    response_size?: number
    context_depth?: number
    concurrency?: number
  } | null
}

export type BenchmarkRunnerRunStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'

export interface BenchmarkRunnerResultRow {
  prompt_size?: number
  response_size?: number
  context_depth?: number
  concurrency?: number
  is_context_prefill_phase?: boolean
  pp_tokens_per_second?: number | null
  pp_tokens_per_second_std?: number | null
  pp_tokens_per_second_request?: number | null
  pp_tokens_per_second_request_std?: number | null
  tg_tokens_per_second?: number | null
  tg_tokens_per_second_std?: number | null
  tg_tokens_per_second_request?: number | null
  tg_tokens_per_second_request_std?: number | null
  peak_tg_tokens_per_second?: number | null
  peak_tg_tokens_per_second_request?: number | null
  ttfr_ms?: number | null
  est_ppt_ms?: number | null
  e2e_ttft_ms?: number | null
}

export interface BenchmarkRunnerRunSummary {
  id: string
  status: BenchmarkRunnerRunStatus
  created_at: string
  started_at?: string | null
  finished_at?: string | null
  duration_seconds?: number | null
  model: string
  model_id: string
  quantization?: string | null
  runtime?: string | null
  base_url?: string
  deployment_id?: string | null
  config: BenchmarkRunnerRunConfig
  benchy_version?: string | null
  error?: string | null
  result_count?: number
  progress?: BenchmarkRunnerRunProgress
}

export interface BenchmarkRunnerRunDetail extends BenchmarkRunnerRunSummary {
  results: BenchmarkRunnerResultRow[]
  csv_filename?: string | null
  report?: {
    benchy_version?: string | null
    latency_mode?: string | null
    latency_ms?: number | null
    prefix_caching_enabled?: boolean | null
  } | null
}

/** One five-second bucket of a serving unit's trailing live throughput. */
export interface LiveHistoryBucket {
  /** When the bucket closed, in Unix epoch seconds. */
  at: number
  output_tok_s: number
  thinking_tok_s: number
  /** Aggregate prompt-processing rate. Measured once a prefill completes. */
  prefill_tok_s: number | null
  /** True when the engine measured the rate; false for a live estimate. */
  prefill_measured: boolean
  /**
   * Prompt tokens `prefill_tok_s` was computed from, and the seconds it was
   * divided by. Both are 0 unless a prefill completed inside this bucket, which
   * is the only moment the engine reports a prompt token count.
   */
  prefill_tokens: number
  prefill_seconds: number
  /** Mean concurrent sessions over the bucket. */
  concurrent: number
  concurrent_peak: number
  output_sessions: number
  thinking_sessions: number
  prefill_sessions: number
  output_active: boolean
  thinking_active: boolean
  output_peak_tok_s: number
  thinking_peak_tok_s: number
  prefill_peak_tok_s: number | null
}

export interface LiveHistorySessionState {
  output_sessions: number
  thinking_sessions: number
  prefill_sessions: number
}

/** One graph: a deployment, pair, or sharded serving group. */
export interface LiveHistorySeries {
  key: string
  group_id: string
  model: string
  deployment_id?: string | null
  instance_id?: number | null
  node_names: string[]
  live_sessions: number
  state: LiveHistorySessionState
  /** When this serving unit was last sampled, in Unix epoch seconds. */
  last_at: number
  bucket_seconds: number
  buckets: LiveHistoryBucket[]
}

export interface LiveHistorySnapshot {
  /** When the snapshot was taken, in Unix epoch seconds. */
  generated_at: number
  /** False when recording is switched off; the series list is then empty. */
  enabled: boolean
  /** Span of one bucket, which equals the sampling interval. */
  bucket_seconds: number
  range_seconds: number
  sample_seconds: number
  series: LiveHistorySeries[]
}
