import { expect, test } from '@playwright/test'

const routes = ['/', '/dashboard', '/explore', '/models', '/cluster', '/switch', '/fan-control', '/chat', '/compare', '/benchmarks', '/usage', '/images', '/storage', '/settings', '/logs']
const benchmarkCurves = [
  { context: 4096, prompt: [5980, 6120, 5100, 4950], generation: [95, 155, 168, 140] },
  { context: 8192, prompt: [5600, 5850, 5300, 5050], generation: [100, 162, 148, 110] },
  { context: 16384, prompt: [5200, 5350, 4800, 4650], generation: [102, 150, 98, 58] },
  { context: 32768, prompt: [5200, 5450, 3000, 2800], generation: [99, 98, 42, 28] },
  { context: 65536, prompt: [3500, 3350, 3900, 3600], generation: [96, 80, 12, 5] },
  { context: 100000, prompt: [2800, 3100, 2500, 2900], generation: [84, 18, 6, 3] },
]

function recentUsageDate() {
  return new Date(Date.now() - 86_400_000).toISOString().slice(0, 10)
}

test.beforeEach(async ({ page }) => {
  let settings = { theme: 'light', default_runtime: 'vllm', default_context_length: 8192, community_api_url: '' }
  await page.route((url) => url.pathname.startsWith('/api/'), async (route) => {
    const path = new URL(route.request().url()).pathname
    let body: unknown = {}
    if (path.endsWith('/fan-control')) body = {
      available: true,
      nodes: [{
        node_id: 'local', node_name: 'This device', local: true,
        fan: { rpm: 4120, duty_byte: 128, duty_pct: 50, temp: 61, local_temp: 58, mode: 'curve', active_settings: { curve_points: [[30, 20], [55, 50], [80, 100]], curve_min_temp: 30, curve_max_temp: 80, min_floor_pct: 20 }, status: 'running', max_speed: false, ts: 1787860800 },
        settings: { mode: 'curve', settings: { curve: { curve_points: [[30, 20], [55, 50], [80, 100]], curve_min_temp: 30, curve_max_temp: 80, min_floor_pct: 20 }, pid: { setpoint: 60, kp: 2, ki: .2, kd: .1, min_floor_pct: 20 }, hysteresis: { hyst_on_temp: 65, hyst_off_temp: 50 }, manual: { manual_duty_pct: 40 } } },
      }],
    }
    else if (path.endsWith('/routeros/presence')) body = { detected: false, nodes: [{ node_id: 'local', node_name: 'This device', detected: false, configured: false, connected: false }] }
    else if (path.endsWith('/routeros')) body = { detected: false, nodes: [{ node_id: 'local', node_name: 'This device', detected: false, configured: false, connected: false, discovery: [], health: [], interfaces: [] }] }
    else if (path.includes('/catalog/models')) body = { items: [], total: 0, next_cursor: null }
    else if (path === '/api/token-stats') body = {
      models: { 'org/test-model': { input: 1500, cached: 500, output: 750, requests: 12, gen_time_s: 25 } },
      total: { input: 1500, cached: 500, output: 750, requests: 12 },
      groups: [{
        key: 'model:org/test-model', label: 'Test workload', merge_group: null, route_target: 'org/test-model', models: ['org/test-model'],
        members: [{ model: 'org/test-model', alias: 'Test workload', merge_group: null, routed_to: null }],
        stats: { input: 1500, input_miss: 1000, cached: 500, measured_cached: 500, estimated_cached: 0, output: 750, requests: 12, gen_tokens: 750, gen_time_s: 25 },
        speed: { tokens: 750, active_time_s: 25, tok_s: 30, legacy: false }, total_cost: 1.25, cost_estimated: false,
      }],
    }
    // Keep usage history inside the page's rolling 30-day trend window.
    else if (path === '/api/token-stats/hourly') body = [{ hour: `${recentUsageDate()}T11`, input: 600, cached: 200, output: 250, requests: 2 }]
    else if (path === '/api/token-stats/daily') body = [{ date: recentUsageDate(), input: 600, cached: 200, output: 250, requests: 2 }]
    else if (path.endsWith('/stats')) body = { cpu_pct: 24, cpu_temp_c: 52, gpus: [{ index: 0, name: 'Test GPU', util: 48, mem_used_mib: 8192, mem_total_mib: 32768, temp: 61 }], active_requests: { 'test-model': { connections: 2, output_tok_s: 18.4, queued: 3 } }, ts: 1787724000 }
    else if (path.endsWith('/inference-queue')) body = { 'dep-1': { model: 'test-model', running: 2, queued: 3, oldest_wait_seconds: 1.5 } }
    else if (path.endsWith('/deployments')) body = { items: [{ id: 'dep-1', alias: 'Test model', runtime: 'vllm', kind: 'managed', model: { repository: 'org/test-model' }, status: 'running', settings: {} }] }
    else if (path.endsWith('/nodes')) body = { items: [{ id: 'local', name: 'This device', local: true, online: true, docker_ready: true, fabric_ready: true, selectable: true }, { id: 'spark-2', name: 'Studio Spark', local: false, online: true, docker_ready: true, fabric_ready: true, selectable: true }] }
    else if (path.endsWith('/onboarding')) body = { role: 'controller', node: { id: 'local', name: 'Studio controller', port: 7878, access_urls: ['https://controller.tailnet.ts.net:7878'] }, controller_reachable: true, join_code: 'PAIR-123', instructions: [] }
    else if (path.endsWith('/benchmark-models')) body = { items: [{
      model_id: 'nvidia/Qwen3.5-35B-A3B-NVFP4', run_count: 12,
      best_prompt_tokens_per_second: 6120, best_generation_tokens_per_second: 168,
      context_windows: benchmarkCurves.map(({ context }) => context), tensor_parallel_sizes: [1, 2],
      latest_at: '2026-08-27T12:00:00Z',
    }] }
    else if (path.includes('/benchmark-models/')) body = {
      model_id: 'nvidia/Qwen3.5-35B-A3B-NVFP4',
      points: benchmarkCurves.flatMap(({ context, prompt, generation }) => [1, 2, 5, 10].map((concurrency, index) => ({
        context_window_size: context, concurrency, tensor_parallel_size: 1,
        prompt_tokens_per_second: prompt[index],
        generation_tokens_per_second: generation[index],
        sample_count: 3,
      }))).concat([{ context_window_size: 16384, concurrency: 1, tensor_parallel_size: 2, prompt_tokens_per_second: 6200, generation_tokens_per_second: 112, sample_count: 2 }]),
    }
    else if (path.includes('/benchmarks')) body = { items: [{
      id: 'run-latest', created_at: '2026-08-27T12:00:00Z', deployment_id: 'dep-1',
      model: { repository: 'nvidia/Qwen3.5-35B-A3B-NVFP4', quantization: 'NVFP4' },
      runtime: 'vllm', hardware: { hardware_class: 'dgx-spark' }, input_tokens: 12240,
      output_tokens: 336, latency_ms: 2000, generation_tokens_per_second: 168,
      cold_start: false, eligible_for_community: true, sync_state: 'synced',
    }], total: 1, limit: 100, offset: 0 }
    else if (path.endsWith('/community/sync')) body = { consent: true, pairing: { status: 'paired' }, outbox: { pending: 1, synced: 4 } }
    else if (path.endsWith('/community/aggregates')) body = { items: [], availability: 'not_configured', evidence_policy: { minimum_samples: 10, exact_match_dimensions: ['model_id', 'quantization', 'tensor_parallel_size', 'prompt_tokens_bucket'], metric: 'inference_tokens_per_second' } }
    else if (path.endsWith('/images')) body = { items: [{ id: 'sha256:remote', repository: 'org/remote-runtime', tag: 'v1', size: 2147483648, runtimes: ['vllm'], node_ids: ['spark-2'], selected_nodes: [{ id: 'spark-2', name: 'Studio Spark' }] }] }
    else if (path.endsWith('/storage/settings')) body = { enabled: true }
    else if (path.endsWith('/storage/transfers')) body = { id: 'job-new', status: 'queued' }
    else if (path.endsWith('/storage')) body = {
      enabled: true,
      nodes: [
        { id: 'local', name: 'This device', online: true, total_size: 2000000000000, models: [{ model_id: 'org/test-model', size_bytes: 16000000000, revision: 'main', file_count: 8 }] },
        { id: 'spark-2', name: 'Studio Spark', online: true, total_size: 2000000000000, models: [] },
        { id: 'spark-3', name: 'Archive Spark', online: true, total_size: 2000000000000, models: [{ model_id: 'org/test-model', size_bytes: 16000000000 }] },
      ],
      jobs: [{ id: 'job-1', model_id: 'org/queued-model', source_node_id: 'local', source_node_name: 'This device', target_node_id: 'spark-2', target_node_name: 'Studio Spark', status: 'running', bytes_total: 1000, bytes_transferred: 300, created_at: 1787724000 }],
      instructions: ['Keep source and target nodes online until the transfer completes.'],
    }
    else if (path.endsWith('/logs') || path.endsWith('/server-logs')) body = { entries: [] }
    else if (path.endsWith('/settings')) {
      if (route.request().method() === 'PUT') settings = route.request().postDataJSON() as typeof settings
      body = settings
    }
    await route.fulfill({ json: body })
  })
})

test('shows each node and GPU utilization without overflow or averaging', async ({ page }, testInfo) => {
  const local = {
    cpu_pct: 12, cpu_model: 'NVIDIA GB10', cpu_temp_c: 51,
    mem: { used: 48 * 1024 ** 3, total: 128 * 1024 ** 3 },
    gpus: [{ index: 0, name: 'NVIDIA GB10', util: 24, temp: 58 }],
    active_requests: {}, ts: Date.now() / 1000,
  }
  const workstation = {
    cpu_pct: 83, cpu_model: 'AMD Ryzen Threadripper PRO 9995WX', cpu_temp_c: 64,
    mem: { used: 96 * 1024 ** 3, total: 256 * 1024 ** 3 },
    gpus: [
      { index: 0, name: 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', util: 15, temp: 49, mem_used_mib: 12 * 1024, mem_total_mib: 96 * 1024 },
      { index: 1, name: 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', util: 95, temp: 79, mem_used_mib: 80 * 1024, mem_total_mib: 96 * 1024 },
    ], active_requests: {}, ts: Date.now() / 1000,
  }
  await page.route('**/api/stats', (route) => route.fulfill({ json: local }))
  await page.route('**/api/v1/nodes', (route) => route.fulfill({ json: { items: [
    { id: 'local', name: 'Studio Spark', local: true, online: true, stats: local },
    { id: 'ws1', name: 'WS1', online: true, stats: workstation },
    { id: 'offline', name: 'Offline worker', online: false, stats: workstation },
    { id: 'hidden', name: 'Hidden worker', hidden_from_dashboard: true, online: true, stats: workstation },
  ] } }))
  await page.goto('/dashboard')
  const spark = page.getByLabel('Resource usage for Studio Spark', { exact: true })
  const ws1 = page.getByLabel('Resource usage for WS1', { exact: true })
  await expect(spark.getByRole('progressbar', { name: 'Studio Spark CPU load', exact: true })).toHaveAttribute('aria-valuenow', '12')
  await expect(ws1.getByRole('progressbar', { name: 'WS1 CPU load', exact: true })).toHaveAttribute('aria-valuenow', '83')
  await expect(ws1.getByRole('progressbar', { name: 'WS1 GPU 0 utilization', exact: true })).toHaveAttribute('aria-valuenow', '15')
  await expect(ws1.getByRole('progressbar', { name: 'WS1 GPU 1 utilization', exact: true })).toHaveAttribute('aria-valuenow', '95')
  await expect(ws1.getByText('80.0 GB used / 96.0 GB', { exact: true })).toBeVisible()
  await expect(page.getByLabel('Resource usage for Offline worker').getByRole('progressbar')).toHaveCount(0)
  await expect(page.getByText('Hidden worker', { exact: true })).toHaveCount(0)
  await expect(page.getByText(/Pooled CPU|Pooled GPU|Pooled RAM/)).toHaveCount(0)
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  await page.screenshot({ path: testInfo.outputPath('node-resource-metrics.png'), fullPage: true })
})

test('shows only deployment activity and errors in Logs', async ({ page }) => {
  await page.route('**/api/v1/logs', async (route) => route.fulfill({ json: { entries: [
    { timestamp: '2026-09-06 12:00:00', level: 'info', source: 'sparkdeck.lifecycle', event: 'launched', message: 'Deployment My model (engine group 1) launched' },
    { timestamp: '2026-09-06 12:01:00', level: 'error', source: 'sparkdeck.lifecycle', event: 'crashed', message: 'Deployment My model (engine group 1) crashed: Out of memory' },
    { level: 'info', message: 'GET /api/state 200 OK' },
  ] } }))
  await page.goto('/logs')
  await expect(page.getByText('Deployment My model (engine group 1) launched', { exact: true })).toBeVisible()
  await expect(page.getByText('GET /api/state 200 OK')).toHaveCount(0)
  await page.getByRole('combobox', { name: 'Event type' }).selectOption('error')
  await expect(page.getByText('Deployment My model (engine group 1) launched', { exact: true })).toHaveCount(0)
  await expect(page.getByText('Deployment My model (engine group 1) crashed: Out of memory', { exact: true })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('keeps the update banner and mobile navigation visible while scrolling', async ({ page }, testInfo) => {
  await page.route('**/api/v1/system-update', (route) => route.fulfill({ json: {
    up_to_date: false, can_update: true, target: { revision: 'abc12345' }, nodes: [],
  } }))
  await page.goto('/settings')
  const banner = page.locator('.update-banner')
  await expect(banner).toBeVisible()
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight))
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(100)
  await expect.poll(() => banner.evaluate((element) => element.getBoundingClientRect().top)).toBe(0)
  const mobileBar = page.locator('.mobile-appbar')
  if (await mobileBar.isVisible()) {
    const bannerBox = await banner.boundingBox()
    const barBox = await mobileBar.boundingBox()
    expect(barBox!.y).toBe(bannerBox!.height)
    await page.getByRole('button', { name: 'Open navigation', exact: true }).click()
    await expect(page.locator('.sidebar')).toHaveClass(/drawer-open/)
    await page.locator('.sidebar').getByRole('button', { name: 'Close navigation' }).click()
  }
  await page.screenshot({ path: testInfo.outputPath('sticky-update-banner.png') })
  await page.getByRole('button', { name: 'Dismiss update notification' }).click()
  await expect(banner).toHaveCount(0)
  if (await mobileBar.isVisible()) {
    await expect.poll(() => mobileBar.evaluate((element) => element.getBoundingClientRect().top)).toBe(0)
  }
})

test('keeps benchmark cards in place during background polling', async ({ page }, testInfo) => {
  const run = {
    id: 'run-live', model: 'org/test-model', model_id: 'org/test-model', status: 'running',
    created_at: '2026-09-06T10:00:00Z', results: [], result_count: 0,
    config: { prompt_sizes: [2048], response_sizes: [128], concurrency_levels: [1], context_depths: [0] },
    progress: { requests_done: 3 },
  }
  let holdPoll = false
  let pendingRequests = 0
  let releasePoll!: () => void
  const pending = new Promise<void>((resolve) => { releasePoll = resolve })
  await page.clock.install()
  await page.route('**/api/v1/benchmark-runner/**', async (route) => {
    const path = new URL(route.request().url()).pathname
    if (holdPoll) {
      pendingRequests += 1
      await pending
    }
    const body = path.endsWith('/status')
      ? { installed: true, version: '0.4.0', active_run_id: run.id }
      : path.endsWith('/models') ? { items: [{ id: run.model, label: run.model }] }
        : path.endsWith('/runs') ? { items: [run] } : run
    await route.fulfill({ json: body })
  })
  await page.goto('/benchmarks')
  await expect(page.getByText('3 requests completed')).toBeVisible()
  const runner = page.locator('.benchmark-runner')
  await runner.getByRole('table', { name: 'Benchmark run history' }).getByText(run.model).click()
  await expect(page.getByRole('region', { name: `Results for run ${run.id}` })).toBeVisible()
  const geometry = () => page.locator('.runner-tool-panel, .runner-config-panel, .runner-active-panel, .runner-history-table, .runner-detail, .benchmark-summary-grid').evaluateAll((cards) => cards.map((card) => {
    const { top, height } = card.getBoundingClientRect()
    return { top: top + window.scrollY, height }
  }))
  const before = await geometry()
  holdPoll = true
  await page.clock.fastForward(2_000)
  await expect.poll(() => pendingRequests).toBe(4)
  await expect(runner.getByText(/Checking for llama-benchy|Loading benchmark runs|Loading run results/)).toHaveCount(0)
  expect(await geometry()).toEqual(before)
  await page.screenshot({ path: testInfo.outputPath('benchmark-polling.png'), fullPage: true })
  run.progress.requests_done = 4
  releasePoll()
  await expect(page.getByText('4 requests completed')).toBeVisible()
  expect(await geometry()).toEqual(before)
})

test('keeps every primary route within the viewport', async ({ page }) => {
  for (const route of routes) {
    await page.goto(route)
    await expect(page.locator('main')).toBeVisible()
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
    expect(overflow, `${route} has horizontal overflow`).toBeLessThanOrEqual(1)
  }
})

test('renders streamed chat reasoning, output, and response metrics', async ({ page }, testInfo) => {
  await page.route('**/v1/chat/completions', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'text/event-stream',
      body: [
        'data: {"choices":[{"delta":{"reasoning_content":"Checking the local runtime and planning the answer."}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Your response now streams as it is generated."}}]}\n\n',
        'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":18},"timings":{"prompt_per_second":1234.5,"predicted_per_second":48.2}}\n\n',
        'data: [DONE]\n\n',
      ].join(''),
    })
  })
  await page.goto('/chat')
  await page.getByRole('textbox', { name: 'Message' }).fill('How does streaming work?')
  await page.getByRole('button', { name: 'Send message' }).click()

  await expect(page.getByText('Your response now streams as it is generated.')).toBeVisible()
  await expect(page.getByText('Checking the local runtime and planning the answer.')).toBeAttached()
  const metrics = page.getByRole('group', { name: 'Response performance' })
  await expect(metrics).toContainText('1234.5 tok/s')
  await expect(metrics).toContainText('48.2 tok/s')
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  if (testInfo.project.name === 'desktop-1440') {
    await page.screenshot({ path: testInfo.outputPath('chat-streaming.png'), fullPage: true })
  }
})

test('renders FanController telemetry and a touch-friendly override', async ({ page }) => {
  await page.goto('/fan-control')
  await expect(page.getByRole('heading', { name: 'Fan Control' })).toBeVisible()
  await expect(page.getByRole('img', { name: 'Fan curve for This device' })).toBeVisible()
  const override = page.getByRole('switch', { name: 'Fan speed override' })
  await expect(override).not.toBeChecked()
  const toggle = override.locator('xpath=..')
  const box = await toggle.boundingBox()
  expect(box?.height ?? 0).toBeGreaterThanOrEqual(44)
})

test('renders lifetime and analysis usage without horizontal overflow', async ({ page }) => {
  await page.goto('/usage')
  await expect(page.getByRole('heading', { name: 'Usage stats', exact: true })).toBeVisible()
  await expect(page.getByRole('table', { name: 'Lifetime model usage' })).toContainText('Test workload')
  await expect(page.getByRole('table', { name: 'Lifetime model usage' })).toContainText('$1.25')
  const trend = page.getByRole('img', { name: 'Daily model token trend for the last 30 days' })
  await expect(trend).toBeVisible()
  await expect(trend).toContainText('All models')
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('filters usage rows and hides columns from the Columns menu', async ({ page }, testInfo) => {
  await page.goto('/usage')
  const table = page.getByRole('table', { name: 'Lifetime model usage' })
  await expect(table).toContainText('Test workload')
  const search = page.getByRole('searchbox', { name: 'Search usage models' })
  await expect(search).toBeVisible()
  await search.fill('missing-model')
  await expect(page.getByText('No matching models')).toBeVisible()
  await search.fill('test-model')
  await expect(table).toContainText('Test workload')

  await page.getByRole('button', { name: 'Columns' }).click()
  const menu = page.getByRole('group', { name: 'Visible columns' })
  await expect(menu).toBeVisible()
  const viewport = page.viewportSize()?.width ?? 0
  const box = await menu.boundingBox()
  expect(box?.x ?? -1).toBeGreaterThanOrEqual(0)
  expect((box?.x ?? 0) + (box?.width ?? 0)).toBeLessThanOrEqual(viewport + 1)
  await menu.getByRole('checkbox', { name: 'Cost' }).uncheck()
  await expect(table).not.toContainText('$1.25')
  if (testInfo.project.name === 'desktop-1440' || testInfo.project.name === 'mobile-320') {
    await page.screenshot({ path: testInfo.outputPath('usage-columns.png'), fullPage: true })
  }
  await page.keyboard.press('Escape')
  await expect(menu).toBeHidden()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)

  await page.reload()
  await expect(page.getByRole('table', { name: 'Lifetime model usage' })).toContainText('Test workload')
  await expect(page.getByRole('table', { name: 'Lifetime model usage' })).not.toContainText('$1.25')
})

test('uses Dashboard as home and keeps Explore on its own route', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible()
  await expect(page.getByLabel('System overview').getByText('52.0°C')).toBeVisible()
  await expect(page.getByText('2 active · 3 queued requests')).toBeVisible()
  await expect(page.getByText('Test model')).toBeVisible()
  await page.goto('/explore')
  await expect(page).toHaveURL(/\/explore$/)
  await expect(page.getByRole('heading', { name: 'Find the right model for your hardware' })).toBeVisible()
})

test('keeps a saved theme after reload', async ({ page }) => {
  await page.goto('/settings')
  await page.getByRole('combobox', { name: 'Appearance' }).selectOption('dark')
  await page.getByRole('button', { name: 'Save settings' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await page.reload()
  await expect(page.getByRole('combobox', { name: 'Appearance' })).toHaveValue('dark')
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
})

test('renders the benchmark explorer dialog in dark mode without overflow', async ({ page }, testInfo) => {
  await page.route('**/api/v1/settings', async (route) => route.fulfill({ json: { theme: 'dark', hf_token_configured: false, community_api_url: '' } }))
  await page.goto('/benchmarks')
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await page.getByRole('button', { name: /^nvidia\/Qwen3.5-35B-A3B-NVFP4 12 runs/ }).click()
  const dialog = page.getByRole('dialog', { name: 'nvidia/Qwen3.5-35B-A3B-NVFP4' })
  await expect(dialog).toBeVisible()
  await expect(dialog.getByRole('img', { name: /^Prompt throughput/ })).toBeVisible()
  await expect(dialog.getByRole('img', { name: /^Text generation throughput/ })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  if (testInfo.project.name === 'desktop-1440') {
    await page.screenshot({ path: testInfo.outputPath('benchmark-explorer-dark.png'), fullPage: true })
  }
})

test('persists the navigation theme toggle after reload', async ({ page }) => {
  await page.goto('/')
  const sidebar = page.getByRole('complementary', { name: 'Primary navigation' })
  if ((page.viewportSize()?.width ?? 0) <= 768) {
    await page.getByRole('button', { name: 'Open navigation' }).click()
  }
  await sidebar.getByRole('button', { name: 'Switch to dark mode' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')

  await page.reload()
  if ((page.viewportSize()?.width ?? 0) <= 768) {
    await page.getByRole('button', { name: 'Open navigation' }).click()
  }
  await expect(sidebar.getByRole('button', { name: 'Switch to light mode' })).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await expect(sidebar).not.toContainText('Local service')
})

test('uses a drawer on mobile and a persistent sidebar on desktop', async ({ page }) => {
  await page.goto('/')
  const menu = page.getByRole('button', { name: 'Open navigation' })
  const sidebar = page.getByRole('complementary', { name: 'Primary navigation' })

  if ((page.viewportSize()?.width ?? 0) <= 768) {
    await expect(menu).toBeVisible()
    await menu.click()
    await expect(sidebar).toHaveClass(/drawer-open/)
    await expect(sidebar.getByRole('link', { name: 'Benchmarks' })).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(sidebar).not.toHaveClass(/drawer-open/)
  } else {
    await expect(menu).toBeHidden()
    await expect(sidebar).toBeVisible()
    await expect(sidebar.getByRole('link', { name: 'Benchmarks' })).toBeVisible()
  }
})

test('renames remote cluster nodes without horizontal overflow', async ({ page }) => {
  let remoteName = 'Studio Spark'
  await page.route('**/api/v1/nodes/*', async (route) => {
    const request = route.request()
    if (request.method() !== 'PATCH') return route.fallback()
    remoteName = (request.postDataJSON() as { name: string }).name
    await route.fulfill({ json: { id: 'spark-2', name: remoteName, online: true, docker_ready: true, fabric_ready: true, selectable: true } })
  })
  await page.route('**/api/v1/nodes', async (route) => {
    await route.fulfill({ json: { items: [{ id: 'local', name: 'This device', local: true, online: true, docker_ready: true, fabric_ready: true, selectable: true }, { id: 'spark-2', name: remoteName, online: true, docker_ready: true, fabric_ready: true, selectable: true }] } })
  })
  await page.goto('/cluster')

  await page.getByRole('button', { name: 'Edit name for Studio Spark' }).click()
  const input = page.getByRole('textbox', { name: 'New name for Studio Spark' })
  await input.fill('Render Spark')
  await page.getByRole('button', { name: 'Save' }).click()
  await expect(page.getByRole('button', { name: 'Edit name for Render Spark' })).toBeVisible()
  await expect(page.getByRole('status').filter({ hasText: 'Renamed Studio Spark to Render Spark.' })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('keeps community sharing disclosure and estimates clear on every viewport', async ({ page }) => {
  let consent = false
  await page.addInitScript(() => {
    const payload = btoa(JSON.stringify({ exp: 4_102_444_800, email: 'test@example.com' }))
      .replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', '')
    localStorage.setItem('sparkdeck.cognito.id_token', `test.${payload}.signature`)
  })
  await page.route('**/api/v1/community/sync', (route) => route.fulfill({ json: { consent, pairing: { status: 'paired' }, outbox: { pending: 0, synced: 4 } } }))
  await page.route('**/api/v1/community/consent', async (route) => {
    consent = Boolean((await route.request().postDataJSON()).enabled)
    await route.fulfill({ json: {} })
  })
  await page.route('**/api/v1/community/aggregates', (route) => route.fulfill({ json: {
    items: [{ model_id: 'org/test-model', quantization: 'UNKNOWN', tensor_parallel_size: 1, prompt_tokens_bucket: 1000, inference_tokens_per_second: 37.2, sample_count: 12, unique_cluster_count: 4 }],
    availability: 'available',
    evidence_policy: { minimum_samples: 10, exact_match_dimensions: ['model_id', 'quantization', 'tensor_parallel_size', 'prompt_tokens_bucket'], metric: 'inference_tokens_per_second' },
  } }))
  await page.route('**/api/v1/catalog/models*', (route) => route.fulfill({ json: {
    items: [{ id: 'org/test-model', author: 'org', downloads: 1200, likes: 42, runtime_compatibility: [], community: { model_id: 'org/test-model', quantization: 'UNKNOWN', tensor_parallel_size: 1, prompt_tokens_bucket: 1000, inference_tokens_per_second: 37.2, sample_count: 12, unique_cluster_count: 4 } }],
    total: 1,
    next_cursor: null,
  } }))

  await page.goto('/benchmarks')
  await expect(page.getByRole('heading', { name: 'Community estimates' })).toBeVisible()
  await page.getByRole('button', { name: 'Review & enable' }).click()
  const dialog = page.getByRole('dialog', { name: 'Enable community sharing?' })
  await expect(dialog).toContainText('Benchmark JSON: model identifier, context-window size, measured inference tok/s')
  await expect(dialog).toContainText('Never in benchmark JSON: prompts or outputs')
  await dialog.getByRole('button', { name: /I understand, enable sharing/ }).click()
  await expect(page.getByText('37.2 tok/s')).toBeVisible()

  await page.goto('/explore')
  await page.getByRole('button', { name: 'Expand org/test-model' }).click()
  const estimate = page.getByLabel('Community inference-speed estimate for org/test-model')
  await expect(estimate).toContainText('37.2 tok/s')
  await expect(estimate).toContainText('8,192-token context window')
  await expect(estimate).toContainText('estimate, not a guarantee')
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('keeps benchmark hardware visible and selectable on both Explore tabs', async ({ page }) => {
  await page.route('**/api/v1/community/session', (route) => route.fulfill({ json: { status: 'signed-in', email: 'test@example.com' } }))
  const base = { model_id: 'org/test-model', quantization: 'NVFP4', tensor_parallel_size: 1, prompt_tokens_bucket: 1000, sample_count: 12, unique_cluster_count: 4 }
  const spark = { ...base, hardware_key: 'spark-one', hardware_label: 'DGX Spark - NVIDIA GB10', hardware: { hardware_class: 'dgx-spark', architecture: 'aarch64', gpu_count: 1, gpus: [{ model: 'NVIDIA GB10', memory_mib: 128000 }] }, inference_tokens_per_second: 42.5 }
  const workstation = { ...base, hardware_key: 'rtx-pro', hardware_label: 'NVIDIA RTX PRO 6000 Blackwell', hardware: { hardware_class: 'workstation', architecture: 'x86_64', gpu_count: 1, gpus: [{ model: 'NVIDIA RTX PRO 6000 Blackwell', memory_mib: 96000 }] }, inference_tokens_per_second: 146.7 }
  await page.route('**/api/v1/community/aggregates', (route) => route.fulfill({ json: { items: [spark, workstation], availability: 'available', evidence_policy: {} } }))
  await page.route('**/api/v1/catalog/models*', (route) => route.fulfill({ json: { items: [{ id: base.model_id, community: workstation }], total: 1 } }))
  await page.goto('/explore')
  const selector = page.getByRole('combobox', { name: 'Benchmark hardware' })
  await expect(selector).toBeVisible()
  await expect(selector).toHaveValue('dgx-spark')
  await page.getByRole('tab', { name: 'Community Run Models' }).click()
  await selector.selectOption('rtx-pro')
  await expect(page.getByText('146.7 tok/s', { exact: true })).toBeVisible()
  await page.getByRole('tab', { name: 'Hugging Face', exact: true }).click()
  await expect(selector).toBeVisible()
  await expect(selector).toHaveValue('rtx-pro')
  await page.getByRole('button', { name: 'Expand org/test-model' }).click()
  await expect(page.getByText(/NVIDIA RTX PRO 6000 Blackwell.*146\.7 tok\/s/)).toBeVisible()
  await selector.selectOption('dgx-spark')
  await page.getByRole('button', { name: 'Expand org/test-model' }).click()
  await expect(page.getByText(/DGX Spark.*42\.5 tok\/s/)).toBeVisible()
  await expect(page.getByText(/146\.7 tok\/s/)).toHaveCount(0)
  await page.getByRole('tab', { name: 'Community Run Models' }).click()
  await expect(selector).toHaveValue('dgx-spark')
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1)
})

test('offers node targets for image pulls and deployments', async ({ page }) => {
  await page.goto('/images')
  await expect(page.getByLabel('Available on Studio Spark')).toContainText('Studio Spark')
  await expect(page.getByLabel('Available on Studio Spark')).not.toContainText('This device')
  await expect(page.getByRole('checkbox', { name: /This device/ })).toBeChecked()
  await page.getByRole('checkbox', { name: /Studio Spark/ }).check()
  await expect(page.getByText('Targets:').locator('..')).toContainText('This device, Studio Spark')

  await page.goto('/models')
  await page.getByRole('button', { name: 'Add model' }).click()
  await expect(page.getByRole('checkbox', { name: /This device/ })).toBeChecked()
  await expect(page.getByRole('checkbox', { name: /This device/ })).toBeEnabled()
  await page.getByRole('checkbox', { name: /Studio Spark/ }).check()
  await page.getByRole('checkbox', { name: /This device/ }).uncheck()
  await expect(page.getByText('Target:').locator('..')).toContainText('Studio Spark')
})

test('keeps storage inventory and transfer controls touch friendly', async ({ page }) => {
  await page.goto('/storage')
  await expect(page.getByRole('heading', { name: 'Storage', exact: true })).toBeVisible()
  await expect(page.getByRole('table', { name: 'Model storage inventory' })).toContainText('org/test-model')
  await expect(page.getByRole('progressbar', { name: 'Transfer org/queued-model progress' })).toHaveAttribute('value', '30')

  const target = page.getByRole('checkbox', { name: /Studio Spark/ })
  await expect(target).toBeEnabled()
  await target.check()
  await expect(page.getByRole('checkbox', { name: /Archive Spark/ })).toBeDisabled()
  await page.getByRole('button', { name: 'Queue transfer' }).click()
  await expect(page.locator('main').getByRole('status')).toContainText('Queued org/test-model for transfer to Studio Spark.')

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('keeps Stop download usable on storage cards and waits for the node confirmation', async ({ page }, testInfo) => {
  let releaseStop!: () => void
  const stopPending = new Promise<void>((resolve) => { releaseStop = resolve })
  let canceled = false
  const job = {
    id: 'download-ws1', kind: 'download', model_id: 'nvidia/Qwen3.8-27B-NVFP4',
    source_node_id: 'huggingface', source_node_name: 'Hugging Face',
    target_node_id: 'ws1', target_node_name: 'WS1', status: 'running', download_cancelable: true,
    bytes_total: 22_000_000_000, bytes_transferred: 4_000_000_000, bytes_per_second: 60_000_000,
    created_at: Date.now() / 1000,
  }
  await page.route('**/api/v1/storage', (route) => route.fulfill({ json: {
    enabled: true, nodes: [{ id: 'ws1', name: 'WS1', online: true, total_size: 4_000_000_000, models: [{ model_id: job.model_id, size_bytes: 4_000_000_000, partial: true }] }],
    jobs: [{ ...job, status: canceled ? 'canceled' : 'running' }], instructions: [],
  } }))
  await page.route('**/api/v1/storage/transfers/download-ws1', async (route) => {
    expect(route.request().method()).toBe('DELETE')
    await stopPending
    canceled = true
    await route.fulfill({ json: { ...job, status: 'canceled' } })
  })
  await page.goto('/storage')
  const card = page.getByRole('region', { name: 'Storage on WS1', exact: true })
  const button = card.getByRole('button', { name: `Stop download of ${job.model_id} on WS1`, exact: true })
  await expect(button).toBeEnabled()
  await expect(page.getByRole('table', { name: 'Model transfer queue' }).getByRole('button', { name: `Stop download of ${job.model_id} on WS1`, exact: true })).toBeEnabled()
  const box = await button.boundingBox()
  expect(box!.width).toBeGreaterThanOrEqual(44)
  await page.screenshot({ path: testInfo.outputPath('storage-stop-download.png'), fullPage: true })
  await button.click()
  await expect(button).toBeDisabled()
  await expect(button).toHaveText('Stopping...')
  await expect(page.getByText(/Stopped download of/)).toHaveCount(0)
  releaseStop()
  await expect(page.getByText(/Stopped download of nvidia\/Qwen3.8-27B-NVFP4 on WS1/)).toBeVisible()
  await expect(page.getByRole('button', { name: `Stop download of ${job.model_id} on WS1`, exact: true })).toHaveCount(0)
  await expect(card.getByRole('button', { name: `Finish download of ${job.model_id} on WS1`, exact: true })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1)
})


test('edits the Load Balancer limit and keeps IP rules in Settings', async ({ page }, testInfo) => {
  await page.goto('/settings')
  const limit = page.getByRole('spinbutton', { name: 'Concurrent prompt processing streams per group' })
  await expect(limit).toHaveValue('1')
  await limit.fill('2')
  await page.getByRole('button', { name: 'Save settings' }).click()
  await expect(page.getByRole('button', { name: 'Save settings' })).toBeDisabled()
  await page.reload()
  await expect(limit).toHaveValue('2')
  await page.getByRole('region', { name: 'Load Balancer' }).screenshot({ path: testInfo.outputPath('load-balancer.png') })
  const routing = page.getByRole('region', { name: 'IP routing rules' })
  await routing.scrollIntoViewIfNeeded()
  await expect(routing.getByLabel('Source IP')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1)
  await routing.screenshot({ path: testInfo.outputPath('ip-routing-rules.png') })
  await page.goto('/usage')
  await expect(page.getByRole('heading', { name: 'IP routing rules' })).toHaveCount(0)
})
