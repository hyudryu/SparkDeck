import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { UsageGroup, UsageSummary } from '../api/types'
import { activityHeatmapCalendar, formatUsageModelName, modelShareItems, parseUsageModelKey, usageMeterDifference, UsagePage } from './UsagePage'

const summary = {
  models: {
    'org/model': { input: 1500, cached: 500, output: 750, requests: 12, gen_time_s: 25 },
  },
  total: { input: 1500, cached: 500, output: 750, requests: 12 },
  groups: [{
    key: 'model:org/model', label: 'Workload', merge_group: null,
    route_target: 'org/model', models: ['org/model'],
    members: [{ model: 'org/model', alias: 'Workload', merge_group: null, routed_to: null }],
    stats: {
      input: 1500, input_miss: 1000, cached: 500, measured_cached: 500,
      estimated_cached: 0, output: 750, requests: 12, gen_tokens: 750,
      gen_time_s: 25,
    },
    speed: { tokens: 750, active_time_s: 25, tok_s: 30, legacy: false },
    total_cost: 1.25, cost_estimated: false,
  }],
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
  window.localStorage.clear()
})

describe('UsagePage', () => {
  it('shows the top seven model shares and combines the remainder as Others', () => {
    const rows = Array.from({ length: 9 }, (_, index) => {
      const rank = index + 1
      const value = (10 - rank) * 100
      return {
        key: `model:model-${rank}`,
        label: `Model ${rank}`,
        merge_group: null,
        route_target: `model-${rank}`,
        models: [`model-${rank}`],
        members: [],
        stats: { input: value, input_miss: value, cached: 0, measured_cached: 0, estimated_cached: 0, output: 0, requests: 1, gen_tokens: 0, gen_time_s: 0 },
        total_cost: 0,
        cost_estimated: false,
      }
    }) satisfies UsageGroup[]

    expect(modelShareItems([...rows].reverse())).toEqual([
      { key: 'model:model-1', label: 'Model 1', value: 900 },
      { key: 'model:model-2', label: 'Model 2', value: 800 },
      { key: 'model:model-3', label: 'Model 3', value: 700 },
      { key: 'model:model-4', label: 'Model 4', value: 600 },
      { key: 'model:model-5', label: 'Model 5', value: 500 },
      { key: 'model:model-6', label: 'Model 6', value: 400 },
      { key: 'model:model-7', label: 'Model 7', value: 300 },
      { key: 'others', label: 'Others', value: 300 },
    ])
  })

  it('derives heatmap month labels and positions from the rendered dates', () => {
    const calendar = activityHeatmapCalendar([], new Date('2026-01-15T12:00:00Z'))

    expect(calendar.months[0]).toMatchObject({ key: '2025-01', label: 'Jan', column: 1 })
    expect(calendar.months.at(-1)).toMatchObject({ key: '2026-01', label: 'Jan' })
    expect(calendar.months.every((month, index) => index === 0 || month.column > calendar.months[index - 1].column)).toBe(true)
  })

  it('measures only counters added after the interval baseline', () => {
    const current = {
      ...summary,
      models: { 'org/model': { input: 1700, cached: 550, output: 825, requests: 15 } },
      total: { input: 1700, cached: 550, output: 825, requests: 15 },
    }

    const measured = usageMeterDifference(current as UsageSummary, summary as UsageSummary)

    expect(measured.totals).toMatchObject({ input: 200, cached: 50, output: 75, requests: 3 })
    expect(measured.models).toEqual([{ model: 'org/model', counters: { input: 200, cached: 50, output: 75, requests: 3 } }])
    expect(measured.totals.input + measured.totals.output).toBe(275)
  })

  it('shows the token scale legend and a hover tooltip on heatmap cells', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly')) return json([])
      if (path.includes('/api/token-stats/daily')) return json([
        { date: '2026-08-26', input: 1800, cached: 500, output: 650, requests: 6, models: { 'org/model': { input: 1800, cached: 500, output: 650, requests: 6 } } },
      ])
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    const { container } = render(<UsagePage />)

    expect(await screen.findByRole('img', { name: 'Daily token activity for the last year' })).toBeInTheDocument()
    const scale = screen.getByText('Less').closest('.usage-heatmap-scale')
    expect(scale).toHaveTextContent('More')
    expect(scale?.querySelectorAll('.usage-heatmap-cell')).toHaveLength(5)
    const activeCell = container.querySelector('.usage-heatmap-cell.level-4')
    expect(activeCell).not.toBeNull()
    await user.hover(activeCell as HTMLElement)
    const tooltip = container.querySelector('.usage-heatmap-tooltip')
    expect(tooltip).toHaveTextContent('2,450 tokens')
    expect(tooltip).toHaveTextContent('Aug 26, 2026')
    await user.unhover(activeCell as HTMLElement)
    expect(container.querySelector('.usage-heatmap-tooltip')).toBeNull()
  })

  it('restores lifetime model accounting and persisted hourly analysis', async () => {
    const recent = new Date()
    recent.setUTCDate(recent.getUTCDate() - 1)
    const recentDate = recent.toISOString().slice(0, 10)
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly')) return json([
        { hour: `${recentDate}T10`, input: 1200, cached: 300, output: 400, requests: 4 },
        { hour: `${recentDate}T11`, input: 600, cached: 200, output: 250, requests: 2 },
      ])
      if (path.includes('/api/token-stats/daily')) return json([
        { date: recentDate, input: 1800, cached: 500, output: 650, requests: 6, models: { 'org/model': { input: 1800, cached: 500, output: 650, requests: 6 } } },
      ])
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    expect(await screen.findByRole('heading', { name: 'Usage stats' })).toBeInTheDocument()
    expect(screen.getByText('Cluster inference accounting')).toBeInTheDocument()
    expect(screen.getByText('Combined token activity and model share from every paired SparkDeck node.')).toBeInTheDocument()
    expect((await screen.findAllByText('Workload')).length).toBeGreaterThan(0)
    expect(screen.getByLabelText('Usage overview')).toHaveTextContent('2,250')
    expect(screen.getByLabelText('Usage overview')).toHaveTextContent('2,450')
    expect(screen.getByRole('table', { name: 'Lifetime model usage' })).toHaveTextContent('30.0 tok/s')
    expect(screen.getByRole('table', { name: 'Lifetime model usage' })).toHaveTextContent('$1.25')
    expect(screen.getByRole('img', { name: 'Daily token activity for the last year' })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Daily model token trend for the last 30 days' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Last 7 days' }))
    expect(screen.getByRole('img', { name: 'Daily model token trend for the last 7 days' })).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(expect.stringContaining('/api/token-stats/hourly?start='), expect.objectContaining({ signal: expect.any(AbortSignal) }))
    expect(fetchMock).toHaveBeenCalledWith(expect.stringContaining('/api/token-stats/daily?start='), expect.objectContaining({ signal: expect.any(AbortSignal) }))
  })

  it('filters usage rows by search and hides columns chosen in the settings', async () => {
    const twoGroups = {
      ...summary,
      groups: [...summary.groups, {
        ...summary.groups[0], key: 'model:other/coder', label: 'Coder', route_target: 'other/coder', models: ['other/coder'],
        members: [{ model: 'other/coder', alias: null, merge_group: null, routed_to: null }],
      }],
    }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/hourly') || path.includes('/daily')) return json([])
      return json(twoGroups)
    }))
    const user = userEvent.setup()
    render(<UsagePage />)

    let table = await screen.findByRole('table', { name: 'Lifetime model usage' })
    expect(within(table).getByText('Workload')).toBeInTheDocument()
    expect(within(table).getByText('Coder')).toBeInTheDocument()
    const search = screen.getByRole('searchbox', { name: 'Search usage models' })
    await user.type(search, 'other/')
    expect(within(table).queryByText('Workload')).not.toBeInTheDocument()
    expect(within(table).getByText('Coder')).toBeInTheDocument()
    await user.clear(search)
    await user.type(search, 'missing-model')
    expect(screen.getByText('No matching models')).toBeInTheDocument()
    await user.clear(search)

    table = screen.getByRole('table', { name: 'Lifetime model usage' })
    expect(within(table).getByRole('columnheader', { name: 'Cost' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /Columns/ }))
    await user.click(within(screen.getByRole('group', { name: 'Visible columns' })).getByRole('checkbox', { name: 'Cost' }))
    expect(within(table).queryByRole('columnheader', { name: 'Cost' })).not.toBeInTheDocument()
    expect(within(table).queryByText('$1.25')).not.toBeInTheDocument()
    expect(JSON.parse(window.localStorage.getItem('sparkdeck.usage.hiddenColumns') ?? '[]')).toEqual(['cost'])
  })

  it('keeps alias and erase controls connected to the existing APIs', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      if (init?.method) return json({ ok: true })
      const path = String(input)
      if (path.includes('/hourly') || path.includes('/daily')) return json([])
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for Workload' }))
    await user.click(screen.getByRole('button', { name: 'Edit usage display for org/model' }))
    const alias = screen.getByRole('textbox', { name: 'Display alias' })
    await user.clear(alias)
    await user.type(alias, 'Local coder')
    await user.type(screen.getByRole('textbox', { name: 'Merge group' }), 'Coding')
    await user.click(screen.getByRole('button', { name: 'Save usage display' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/alias', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({ model: 'org/model', alias: 'Local coder', merge_group: 'Coding' }),
    })))

    await user.click(screen.getByRole('button', { name: 'Erase' }))
    await user.click(within(await screen.findByRole('dialog', { name: 'Erase usage for org/model?' })).getByRole('button', { name: 'Erase usage' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/org%2Fmodel', expect.objectContaining({ method: 'DELETE' })))
  })

  it('shows persisted deployment pricing and saves only changed values', async () => {
    const pricedSummary = {
      ...summary,
      groups: summary.groups.map((group) => ({
        ...group,
        members: group.members.map((member) => ({
          ...member,
          deployment_id: 'deployment / one',
          pricing: {
            input_cost_per_1m: 1.25,
            cache_cost_per_1m: 0,
            output_cost_per_1m: 2.5,
          },
        })),
      })),
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      if (init?.method) return json({ ok: true })
      if (String(input).includes('/hourly') || String(input).includes('/daily')) return json([])
      return json(pricedSummary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for Workload' }))
    const inputPrice = screen.getByRole('spinbutton', { name: 'Input price for org/model' })
    const cachedPrice = screen.getByRole('spinbutton', { name: 'Cached input price for org/model' })
    const outputPrice = screen.getByRole('spinbutton', { name: 'Output price for org/model' })
    const save = screen.getByRole('button', { name: 'Save pricing' })
    expect(inputPrice).toHaveValue(1.25)
    expect(cachedPrice).toHaveValue(0)
    expect(outputPrice).toHaveValue(2.5)
    expect(save).toBeDisabled()

    await user.clear(cachedPrice)
    await user.type(cachedPrice, '0.15')
    expect(save).toBeEnabled()
    await user.click(save)

    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/deployments/deployment%20%2F%20one/pricing', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({
        input_cost_per_1m: 1.25,
        cache_cost_per_1m: 0.15,
        output_cost_per_1m: 2.5,
      }),
    })))
    expect(await screen.findByText('Updated recorded pricing for org/model.')).toBeInTheDocument()
    expect(save).toBeDisabled()
  })

  it('records pricing for a usage key that no deployment owns', async () => {
    const unlinkedSummary = {
      ...summary,
      groups: summary.groups.map((group) => ({
        ...group,
        members: group.members.map((member) => ({
          ...member,
          deployment_id: null,
          pricing_model: 'org/model',
          pricing: {
            input_cost_per_1m: null,
            cache_cost_per_1m: null,
            output_cost_per_1m: null,
          },
        })),
      })),
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      if (init?.method) return json({ ok: true })
      if (String(input).includes('/hourly') || String(input).includes('/daily')) return json([])
      return json(unlinkedSummary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for Workload' }))
    const outputPrice = screen.getByRole('spinbutton', { name: 'Output price for org/model' })
    const save = screen.getByRole('button', { name: 'Save pricing' })
    expect(outputPrice).toBeEnabled()
    expect(save).toBeDisabled()

    await user.type(outputPrice, '2')
    expect(save).toBeEnabled()
    await user.click(save)

    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/pricing', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({
        model: 'org/model',
        input_cost_per_1m: null,
        cache_cost_per_1m: null,
        output_cost_per_1m: 2,
      }),
    })))
    expect(await screen.findByText('Updated recorded pricing for org/model.')).toBeInTheDocument()
    expect(save).toBeDisabled()
  })

  it('keeps pricing read-only when usage cannot be linked to one deployment', async () => {
    const unownedSummary = {
      ...summary,
      groups: summary.groups.map((group) => ({
        ...group,
        members: group.members.map((member) => ({
          ...member,
          deployment_id: null,
          pricing: null,
          pricing_model: null,
        })),
      })),
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      if (String(input).includes('/hourly') || String(input).includes('/daily')) return json([])
      return json(unownedSummary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for Workload' }))
    expect(screen.getByText('Pricing unavailable because no unique deployment is linked to this usage key.')).toBeInTheDocument()
    expect(screen.getByRole('spinbutton', { name: 'Input price for org/model' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Save pricing' })).toBeDisabled()
    expect(fetchMock.mock.calls.every(([path]) => !String(path).includes('/token-cost/'))).toBe(true)
  })

  it('starts and stops an interval meter at the bottom of the page', async () => {
    const current = {
      ...summary,
      models: { 'org/model': { input: 1700, cached: 550, output: 825, requests: 15 } },
      total: { input: 1700, cached: 550, output: 825, requests: 15 },
    }
    let syncReads = 0
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly')) return json([])
      if (path.includes('/api/token-stats/daily')) return json([])
      if (path === '/api/token-stats/sync') {
        expect(init?.method).toBe('POST')
        syncReads += 1
        return json(syncReads === 1 ? summary : current)
      }
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    const meter = await screen.findByLabelText('Token usage meter')
    const routing = screen.getByRole('heading', { name: 'Model routing rules' }).closest('.usage-routing-panel')
    expect(routing).not.toBeNull()
    expect((routing as Element).compareDocumentPosition(meter) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(meter).toHaveTextContent('Meter not started')
    expect(within(meter).getByRole('button', { name: 'Start' })).toBeEnabled()
    expect(within(meter).getByRole('button', { name: 'Stop' })).toBeDisabled()

    await user.click(within(meter).getByRole('button', { name: 'Start' }))
    await waitFor(() => expect(within(meter).getByRole('button', { name: 'Stop' })).toBeEnabled())
    expect(meter).toHaveTextContent('Measuring tokens used since you pressed Start')

    await user.click(within(meter).getByRole('button', { name: 'Stop' }))
    await waitFor(() => expect(meter).toHaveTextContent('Measurement stopped'))
    expect(meter).toHaveTextContent('275')
    expect(meter).toHaveTextContent('200')
    expect(meter).toHaveTextContent('75')
    expect(within(meter).getByRole('table', { name: 'Measured usage by model' })).toHaveTextContent('org/model')
    expect(fetchMock.mock.calls.every(([path]) => String(path) !== '/api/token-stats/reset')).toBe(true)
  })

  it('keeps measuring when the final cluster sync fails and allows Stop to retry', async () => {
    let stopAttempts = 0
    const current = {
      ...summary,
      models: { 'org/model': { input: 1600, cached: 525, output: 800, requests: 13 } },
      total: { input: 1600, cached: 525, output: 800, requests: 13 },
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      if (path === '/api/token-stats/sync') {
        if (stopAttempts === 0) {
          stopAttempts += 1
          return json(summary)
        }
        stopAttempts += 1
        return stopAttempts === 2 ? json({ detail: 'Worker: timed out' }, 503) : json(current)
      }
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    const meter = await screen.findByLabelText('Token usage meter')
    await user.click(within(meter).getByRole('button', { name: 'Start' }))
    await waitFor(() => expect(within(meter).getByRole('button', { name: 'Stop' })).toBeEnabled())
    await user.click(within(meter).getByRole('button', { name: 'Stop' }))

    expect(await within(meter).findByRole('alert')).toHaveTextContent('Worker: timed out')
    expect(meter).toHaveTextContent('Measuring tokens used since you pressed Start')
    expect(within(meter).getByRole('button', { name: 'Stop' })).toBeEnabled()

    await user.click(within(meter).getByRole('button', { name: 'Stop' }))
    await waitFor(() => expect(meter).toHaveTextContent('Measurement stopped'))
    expect(meter).toHaveTextContent('150')
    expect(within(meter).queryByRole('alert')).not.toBeInTheDocument()
  })

  it('leaves the meter stopped when the authoritative baseline sync fails', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      if (path === '/api/token-stats/sync') return json({ detail: 'Worker: timed out' }, 503)
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    const meter = await screen.findByLabelText('Token usage meter')
    await user.click(within(meter).getByRole('button', { name: 'Start' }))

    expect(await within(meter).findByRole('alert')).toHaveTextContent('Worker: timed out')
    expect(meter).toHaveTextContent('Meter not started')
    expect(within(meter).getByRole('button', { name: 'Start' })).toBeEnabled()
    expect(within(meter).getByRole('button', { name: 'Stop' })).toBeDisabled()
  })

  it('clears a transient polling error after the next successful sample', async () => {
    vi.useFakeTimers()
    let meterStarted = false
    let pollReads = 0
    const current = {
      ...summary,
      models: { 'org/model': { input: 1600, cached: 525, output: 800, requests: 13 } },
      total: { input: 1600, cached: 525, output: 800, requests: 13 },
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      if (path === '/api/token-stats/sync') {
        meterStarted = true
        return json(summary)
      }
      if (path === '/api/token-stats' && meterStarted) {
        pollReads += 1
        if (pollReads === 1) return json({ detail: 'Temporary sample failure' }, 503)
        return json(current)
      }
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<UsagePage />)
    await act(async () => { await Promise.resolve() })

    const meter = screen.getByLabelText('Token usage meter')
    await act(async () => {
      fireEvent.click(within(meter).getByRole('button', { name: 'Start' }))
      await Promise.resolve()
    })

    await act(() => vi.advanceTimersByTimeAsync(2_000))
    expect(within(meter).getByRole('alert')).toHaveTextContent('Temporary sample failure')

    await act(() => vi.advanceTimersByTimeAsync(2_000))
    expect(within(meter).queryByRole('alert')).not.toBeInTheDocument()
    expect(meter).toHaveTextContent('150')
  })

  it('waits for a slow token sample to settle before scheduling another poll', async () => {
    vi.useFakeTimers()
    let summaryReads = 0
    let resolveSlowSample!: (response: Response) => void
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      if (path === '/api/token-stats/sync') return json(summary)
      if (path === '/api/token-stats') {
        summaryReads += 1
        if (summaryReads === 2) return new Promise<Response>((resolve) => { resolveSlowSample = resolve })
      }
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<UsagePage />)
    await act(async () => { await Promise.resolve() })

    const meter = screen.getByLabelText('Token usage meter')
    await act(async () => {
      fireEvent.click(within(meter).getByRole('button', { name: 'Start' }))
      await Promise.resolve()
    })
    await act(() => vi.advanceTimersByTimeAsync(2_000))
    expect(summaryReads).toBe(2)

    await act(() => vi.advanceTimersByTimeAsync(6_000))
    expect(summaryReads).toBe(2)

    await act(async () => {
      resolveSlowSample(json(summary))
      await Promise.resolve()
    })
    await act(() => vi.advanceTimersByTimeAsync(1_999))
    expect(summaryReads).toBe(2)
    await act(() => vi.advanceTimersByTimeAsync(1))
    expect(summaryReads).toBe(3)
  })

  it('edits and removes usage routing rules from the display dialog', async () => {
    const rules: Record<string, string> = { 'org/model': 'org/target' }
    const routed = {
      ...summary,
      models: { 'org/model': summary.models['org/model'], 'org/target': { input: 900, cached: 100, output: 400, requests: 5 } },
      groups: [{
        key: 'model:org/target', label: 'org/target', merge_group: null,
        route_target: 'org/target', models: ['org/model', 'org/target'],
        members: [
          { model: 'org/model', alias: null, merge_group: null, routed_to: 'org/target' },
          { model: 'org/target', alias: null, merge_group: null, routed_to: null },
        ],
        stats: {
          input: 2400, input_miss: 1900, cached: 600, measured_cached: 600,
          estimated_cached: 0, output: 1150, requests: 17, gen_tokens: 1150,
          gen_time_s: 30,
        },
        speed: null,
        total_cost: 1.5, cost_estimated: false,
      }],
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      const path = String(input)
      if (init?.method === 'PUT' && path === '/api/token-stats/rules') {
        const body = JSON.parse(String(init?.body)) as { source: string; destination: string }
        rules[body.source] = body.destination
        return json({ ok: true })
      }
      if (init?.method === 'DELETE' && path.startsWith('/api/token-stats/rules/')) {
        delete rules[decodeURIComponent(path.replace('/api/token-stats/rules/', ''))]
        return json({ ok: true })
      }
      if (init?.method) return json({ ok: true })
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      return json({ ...routed, routing_rules: rules })
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for org/target' }))
    await user.click(screen.getByRole('button', { name: 'Edit usage display for org/model' }))
    expect(screen.getByRole('combobox', { name: 'Route usage to' })).toHaveValue('org/target')
    const options = [...document.querySelectorAll('#usage-route-destinations option')].map((option) => option.getAttribute('value'))
    expect(options).toContain('org/target')
    expect(options).not.toContain('org/model')

    await user.clear(screen.getByRole('combobox', { name: 'Route usage to' }))
    await user.type(screen.getByRole('combobox', { name: 'Route usage to' }), 'org/other')
    await user.click(screen.getByRole('button', { name: 'Save usage display' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/rules', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({ source: 'org/model', destination: 'org/other' }),
    })))
    await screen.findByText('Updated usage display for org/model.')

    await user.click(await screen.findByRole('button', { name: 'Edit usage display for org/model' }))
    expect(screen.getByRole('combobox', { name: 'Route usage to' })).toHaveValue('org/other')
    await user.clear(screen.getByRole('combobox', { name: 'Route usage to' }))
    await user.click(screen.getByRole('button', { name: 'Save usage display' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/rules/org%2Fmodel', expect.objectContaining({ method: 'DELETE' })))
  })

  it('adds, updates, and removes rules from the visible routing manager', async () => {
    const rules: Record<string, string> = { 'org/legacy': 'org/target' }
    const routedSummary = {
      ...summary,
      models: {
        'org/model': summary.models['org/model'],
        'org/target': { input: 900, cached: 100, output: 400, requests: 5 },
        'org/legacy': { input: 300, cached: 0, output: 100, requests: 2 },
      },
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      const path = String(input)
      if (init?.method === 'PUT' && path === '/api/token-stats/rules') {
        const body = JSON.parse(String(init.body)) as { source: string; destination: string }
        rules[body.source] = body.destination
        return json({ ok: true })
      }
      if (init?.method === 'DELETE' && path.startsWith('/api/token-stats/rules/')) {
        delete rules[decodeURIComponent(path.replace('/api/token-stats/rules/', ''))]
        return json({ ok: true })
      }
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      return json({ ...routedSummary, routing_rules: { ...rules } })
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    const form = await screen.findByRole('form', { name: 'Add model routing rule' })
    expect(form).toBeInTheDocument()
    expect(screen.getByLabelText('Current model routing rules')).toHaveTextContent('org/legacy')
    expect(screen.getByLabelText('Current model routing rules')).toHaveTextContent('org/target')

    await user.selectOptions(screen.getByRole('combobox', { name: 'Source model' }), 'org/model')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Destination model' }), 'org/target')
    await user.click(screen.getByRole('button', { name: 'Add rule' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/rules', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({ source: 'org/model', destination: 'org/target' }),
    })))
    expect(await screen.findByRole('button', { name: 'Remove routing rule for org/model' })).toBeInTheDocument()

    await user.selectOptions(screen.getByRole('combobox', { name: 'Source model' }), 'org/legacy')
    expect(screen.getByRole('button', { name: 'Update rule' })).toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Destination model' }), 'org/model')
    await user.click(screen.getByRole('button', { name: 'Update rule' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/rules', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({ source: 'org/legacy', destination: 'org/model' }),
    })))

    await user.click(screen.getByRole('button', { name: 'Remove routing rule for org/legacy' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/rules/org%2Flegacy', expect.objectContaining({ method: 'DELETE' })))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Remove routing rule for org/legacy' })).not.toBeInTheDocument())
  })

  it('keeps a route-only save from overwriting the source merge group', async () => {
    const routed = {
      ...summary,
      models: { 'org/model': summary.models['org/model'], 'org/target': { input: 900, cached: 100, output: 400, requests: 5 } },
      merge_groups: {},
      groups: [{
        key: 'group:Workspace', label: 'Workspace', merge_group: 'Workspace',
        route_target: null, models: ['org/model', 'org/target'],
        members: [
          { model: 'org/model', alias: null, merge_group: 'Workspace', routed_to: 'org/target' },
          { model: 'org/target', alias: null, merge_group: 'Workspace', routed_to: null },
        ],
        stats: {
          input: 2400, input_miss: 1900, cached: 600, measured_cached: 600,
          estimated_cached: 0, output: 1150, requests: 17, gen_tokens: 1150,
          gen_time_s: 30,
        },
        speed: null,
        total_cost: 1.5, cost_estimated: false,
      }],
      routing_rules: { 'org/model': 'org/target' },
    }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      if (init?.method) return json({ ok: true })
      if (String(input).includes('/api/token-stats/hourly') || String(input).includes('/api/token-stats/daily')) return json([])
      return json(routed)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for Workspace' }))
    await user.click(screen.getByRole('button', { name: 'Edit usage display for org/model' }))
    expect(screen.getByRole('textbox', { name: 'Merge group' })).toHaveValue('')
    await user.click(screen.getByRole('button', { name: 'Save usage display' }))
    await screen.findByText('Updated usage display for org/model.')

    expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/alias', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({ model: 'org/model', alias: null }),
    }))
    expect(fetchMock.mock.calls.every(([path]) => !String(path).includes('/api/token-stats/rules'))).toBe(true)
  })

  it('sends an explicit clear when a configured merge group is removed', async () => {
    const grouped = { ...summary, merge_groups: { 'org/model': 'Legacy' } }
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      if (init?.method) return json({ ok: true })
      if (String(input).includes('/api/token-stats/hourly') || String(input).includes('/api/token-stats/daily')) return json([])
      return json(grouped)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for Workload' }))
    await user.click(screen.getByRole('button', { name: 'Edit usage display for org/model' }))
    expect(screen.getByRole('textbox', { name: 'Merge group' })).toHaveValue('Legacy')
    await user.clear(screen.getByRole('textbox', { name: 'Merge group' }))
    await user.click(screen.getByRole('button', { name: 'Save usage display' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/alias', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({ model: 'org/model', alias: 'Workload', merge_group: null }),
    })))
  })

  it('surfaces routing rule validation errors inside the display dialog', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      const path = String(input)
      if (init?.method === 'PUT' && path === '/api/token-stats/rules') return json({ detail: 'routing rules cannot contain a cycle' }, 400)
      if (init?.method) return json({ ok: true })
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    await user.click(await screen.findByRole('button', { name: 'Show details for Workload' }))
    await user.click(screen.getByRole('button', { name: 'Edit usage display for org/model' }))
    await user.type(screen.getByRole('combobox', { name: 'Route usage to' }), 'org/other')
    await user.click(screen.getByRole('button', { name: 'Save usage display' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('routing rules cannot contain a cycle')
    expect(screen.getByRole('dialog', { name: 'Edit usage model' })).toBeInTheDocument()
  })

  it('surfaces historical analysis failures independently with a retry', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly')) return json({ detail: 'history unavailable' }, 503)
      if (path.includes('/api/token-stats/daily')) return json([])
      return json(summary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()

    render(<UsagePage />)

    expect(await screen.findByRole('alert')).toHaveTextContent('Historical usage: history unavailable')
    expect(screen.getByLabelText('Usage overview')).toHaveTextContent('2,250')
    const callsBeforeRetry = fetchMock.mock.calls.length
    await user.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThan(callsBeforeRetry))
  })

  it('keeps IP request routing out of Usage', async () => {
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      return json(summary)
    }))
    render(<UsagePage />)
    await screen.findByLabelText('Usage overview')
    expect(screen.queryByLabelText('Source IP')).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'IP routing rules' })).not.toBeInTheDocument()
  })

  it('displays deduplicated decode_time_s instead of summed gen_time_s and formats boundaries cleanly', async () => {
    const concurrentSummary = {
      ...summary,
      groups: [
        {
          ...summary.groups[0],
          key: 'model:org/concurrent',
          label: 'Concurrent Model',
          route_target: 'org/concurrent',
          models: ['org/concurrent'],
          members: [{ model: 'org/concurrent', alias: 'Concurrent Model', merge_group: null, routed_to: null }],
          stats: {
            ...summary.groups[0].stats,
            output: 160_000,
            gen_tokens: 160_000,
            gen_time_s: 7680,
            decode_time_s: 480,
          },
        },
        {
          ...summary.groups[0],
          key: 'model:org/boundary',
          label: 'Boundary Model',
          route_target: 'org/boundary',
          models: ['org/boundary'],
          members: [{ model: 'org/boundary', alias: 'Boundary Model', merge_group: null, routed_to: null }],
          stats: {
            ...summary.groups[0].stats,
            output: 1000,
            gen_tokens: 1000,
            gen_time_s: 59.98,
            decode_time_s: 59.98,
          },
        },
      ],
    }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      return json(concurrentSummary)
    }))
    render(<UsagePage />)

    const table = await screen.findByRole('table', { name: 'Lifetime model usage' })
    expect(within(table).getByText('8.0 min decode')).toBeInTheDocument()
    expect(within(table).queryByText('2.1 hr decode')).not.toBeInTheDocument()
    expect(within(table).getByText('1.0 min decode')).toBeInTheDocument()
  })

  it('parses Hugging Face snapshot paths and variant tags into clean display names', () => {
    const rawSnapshot = '/home/hyudryu/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-FP4-Local/snapshots/76348ddb2be2e35e39ecfc00e75dc07703f4f3d5 [modelopt_mixed+bfloat16]'
    expect(parseUsageModelKey(rawSnapshot)).toEqual({
      name: 'nvidia/GLM-5.3-Flash-FP4-Local',
      variant: 'modelopt_mixed+bfloat16',
      revision: '76348ddb2be2e35e39ecfc00e75dc07703f4f3d5',
    })
    expect(formatUsageModelName(rawSnapshot)).toBe('nvidia/GLM-5.3-Flash-FP4-Local')
    expect(formatUsageModelName('C:\\Users\\mark\\.cache\\huggingface\\hub\\models--nvidia--GLM-5.3-Flash-FP4-Local\\snapshots\\76348ddb [fp8]')).toBe('nvidia/GLM-5.3-Flash-FP4-Local')
    expect(formatUsageModelName('models--org--model/snapshots/deadbeef/model.gguf')).toBe('org/model')
    expect(formatUsageModelName('org/model [awq]')).toBe('org/model')
    expect(formatUsageModelName('/data/models/local-weights [fp8]')).toBe('/data/models/local-weights')
  })

  it('displays HF snapshot usage keys cleanly across charts, table, routing, and meter while keeping raw keys for API actions', async () => {
    const rawKey = '/home/hyudryu/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-FP4-Local/snapshots/76348ddb2be2e35e39ecfc00e75dc07703f4f3d5 [modelopt_mixed+bfloat16]'
    const recent = new Date()
    recent.setUTCDate(recent.getUTCDate() - 1)
    const recentDate = recent.toISOString().slice(0, 10)
    const snapshotSummary = {
      models: { [rawKey]: { input: 2000, cached: 400, output: 800, requests: 10, gen_time_s: 20 } },
      total: { input: 2000, cached: 400, output: 800, requests: 10 },
      groups: [{
        key: `model:${rawKey}`,
        label: 'nvidia/GLM-5.3-Flash-FP4-Local',
        merge_group: null,
        route_target: rawKey,
        models: [rawKey],
        members: [{ model: rawKey, alias: null, merge_group: null, routed_to: null }],
        stats: {
          input: 2000, input_miss: 1600, cached: 400, measured_cached: 400,
          estimated_cached: 0, output: 800, requests: 10, gen_tokens: 800, gen_time_s: 20,
        },
        speed: { tokens: 800, active_time_s: 20, tok_s: 40, legacy: false },
        total_cost: 0,
        cost_estimated: false,
      }],
    }
    const afterMeterSummary = {
      ...snapshotSummary,
      models: { [rawKey]: { input: 2300, cached: 500, output: 950, requests: 12 } },
      total: { input: 2300, cached: 500, output: 950, requests: 12 },
    }
    let syncCalls = 0
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      const path = String(input)
      if (path === '/api/token-stats/sync') {
        syncCalls += 1
        return json(syncCalls === 1 ? snapshotSummary : afterMeterSummary)
      }
      if (init?.method) return json({ ok: true })
      if (path.includes('/api/token-stats/hourly')) return json([])
      if (path.includes('/api/token-stats/daily')) return json([
        { date: recentDate, input: 2000, cached: 400, output: 800, requests: 10, models: { [rawKey]: { input: 2000, cached: 400, output: 800, requests: 10 } } },
      ])
      return json(snapshotSummary)
    })
    vi.stubGlobal('fetch', fetchMock)
    const user = userEvent.setup()
    render(<UsagePage />)

    const table = await screen.findByRole('table', { name: 'Lifetime model usage' })
    expect(within(table).getByText('nvidia/GLM-5.3-Flash-FP4-Local')).toBeInTheDocument()
    expect(within(table).getByText('modelopt_mixed+bfloat16')).toBeInTheDocument()
    expect(within(table).queryByText(/\/home\/hyudryu/)).not.toBeInTheDocument()

    const trend = screen.getByRole('img', { name: 'Daily model token trend for the last 30 days' })
    expect(trend).toHaveTextContent('nvidia/GLM-5.3-Flash-FP4-Local')
    expect(trend).not.toHaveTextContent('/home/hyudryu')

    const sourceSelect = screen.getByRole('combobox', { name: 'Source model' })
    const sourceOption = within(sourceSelect).getByRole('option', { name: 'nvidia/GLM-5.3-Flash-FP4-Local' }) as HTMLOptionElement
    expect(sourceOption.value).toBe(rawKey)

    const meter = screen.getByLabelText('Token usage meter')
    await user.click(within(meter).getByRole('button', { name: 'Start' }))
    await waitFor(() => expect(within(meter).getByRole('button', { name: 'Stop' })).toBeEnabled())
    await user.click(within(meter).getByRole('button', { name: 'Stop' }))
    await waitFor(() => expect(meter).toHaveTextContent('Measurement stopped'))
    const meterTable = within(meter).getByRole('table', { name: 'Measured usage by model' })
    expect(meterTable).toHaveTextContent('nvidia/GLM-5.3-Flash-FP4-Local')
    expect(meterTable).not.toHaveTextContent('/home/hyudryu')

    await user.click(screen.getByRole('button', { name: 'Show details for nvidia/GLM-5.3-Flash-FP4-Local' }))
    const details = screen.getByLabelText('Models in nvidia/GLM-5.3-Flash-FP4-Local')
    expect(within(details).getByText(rawKey)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: `Edit usage display for ${rawKey}` }))
    await user.type(screen.getByRole('textbox', { name: 'Display alias' }), 'GLM Local')
    await user.click(screen.getByRole('button', { name: 'Save usage display' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/token-stats/alias', expect.objectContaining({
      method: 'PUT',
      body: JSON.stringify({ model: rawKey, alias: 'GLM Local' }),
    })))
  })

  it('disambiguates duplicate clean names by variant in model share', () => {
    const base = '/home/hyudryu/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-FP4-Local/snapshots/76348ddb'
    const rows = [
      {
        ...summary.groups[0],
        key: `model:${base} [modelopt_mixed+bfloat16]`,
        label: 'nvidia/GLM-5.3-Flash-FP4-Local',
        route_target: `${base} [modelopt_mixed+bfloat16]`,
        models: [`${base} [modelopt_mixed+bfloat16]`],
        members: [],
        stats: { ...summary.groups[0].stats, input: 1000, input_miss: 1000, cached: 0, output: 500 },
      },
      {
        ...summary.groups[0],
        key: `model:${base} [fp8]`,
        label: 'nvidia/GLM-5.3-Flash-FP4-Local',
        route_target: `${base} [fp8]`,
        models: [`${base} [fp8]`],
        members: [],
        stats: { ...summary.groups[0].stats, input: 500, input_miss: 500, cached: 0, output: 200 },
      },
    ] satisfies UsageGroup[]

    expect(modelShareItems(rows)).toEqual([
      { key: `model:${base} [modelopt_mixed+bfloat16]`, label: 'nvidia/GLM-5.3-Flash-FP4-Local (modelopt_mixed+bfloat16)', value: 1500 },
      { key: `model:${base} [fp8]`, label: 'nvidia/GLM-5.3-Flash-FP4-Local (fp8)', value: 700 },
    ])
  })

  it('disambiguates colliding snapshot revisions in accounting rows and model share', async () => {
    const revA = '/cache/hub/models--org--repo/snapshots/11111111aaaa [fp8]'
    const revB = '/cache/hub/models--org--repo/snapshots/22222222bbbb [fp8]'
    const collidingSummary = {
      models: {
        [revA]: { input: 1000, cached: 0, output: 500, requests: 2, gen_time_s: 10 },
        [revB]: { input: 600, cached: 0, output: 300, requests: 1, gen_time_s: 6 },
      },
      total: { input: 1600, cached: 0, output: 800, requests: 3 },
      groups: [
        {
          ...summary.groups[0],
          key: `model:${revA}`,
          label: 'org/repo',
          route_target: revA,
          models: [revA],
          members: [{ model: revA, alias: null, merge_group: null, routed_to: null }],
          stats: { ...summary.groups[0].stats, input: 1000, input_miss: 1000, cached: 0, output: 500, requests: 2 },
        },
        {
          ...summary.groups[0],
          key: `model:${revB}`,
          label: 'org/repo',
          route_target: revB,
          models: [revB],
          members: [{ model: revB, alias: null, merge_group: null, routed_to: null }],
          stats: { ...summary.groups[0].stats, input: 600, input_miss: 600, cached: 0, output: 300, requests: 1 },
        },
      ],
    }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      return json(collidingSummary)
    }))
    render(<UsagePage />)

    const table = await screen.findByRole('table', { name: 'Lifetime model usage' })
    expect(within(table).getAllByText('org/repo')).toHaveLength(2)
    expect(within(table).getByText('fp8 · 11111111')).toBeInTheDocument()
    expect(within(table).getByText('fp8 · 22222222')).toBeInTheDocument()
    expect(modelShareItems(collidingSummary.groups)).toEqual([
      { key: `model:${revA}`, label: 'org/repo (fp8) · 11111111', value: 1500 },
      { key: `model:${revB}`, label: 'org/repo (fp8) · 22222222', value: 900 },
    ])
  })

  it('sorts accounting rows numerically by Output tokens independently of Cache hit', async () => {
    const unsortedSummary = {
      models: {
        'org/high-cache-low-out': { input: 7_000_000_000, cached: 6_800_000_000, output: 22_900_000, requests: 53_300 },
        'org/mid-cache-high-out': { input: 3_300_000_000, cached: 2_800_000_000, output: 132_000_000, requests: 163_500 },
        'org/top-both': { input: 19_700_000_000, cached: 18_500_000_000, output: 153_100_000, requests: 190_900 },
      },
      total: { input: 30_000_000_000, cached: 28_100_000_000, output: 308_000_000, requests: 407_700 },
      groups: [
        {
          ...summary.groups[0],
          key: 'model:org/high-cache-low-out',
          label: 'High Cache Low Out',
          route_target: 'org/high-cache-low-out',
          models: ['org/high-cache-low-out'],
          members: [],
          stats: { ...summary.groups[0].stats, input: 7_000_000_000, input_miss: 200_000_000, cached: 6_800_000_000, output: 22_900_000, requests: 53_300 },
        },
        {
          ...summary.groups[0],
          key: 'model:org/mid-cache-high-out',
          label: 'Mid Cache High Out',
          route_target: 'org/mid-cache-high-out',
          models: ['org/mid-cache-high-out'],
          members: [],
          stats: { ...summary.groups[0].stats, input: 3_300_000_000, input_miss: 500_000_000, cached: 2_800_000_000, output: 132_000_000, requests: 163_500 },
        },
        {
          ...summary.groups[0],
          key: 'model:org/top-both',
          label: 'Top Both',
          route_target: 'org/top-both',
          models: ['org/top-both'],
          members: [],
          stats: { ...summary.groups[0].stats, input: 19_700_000_000, input_miss: 1_200_000_000, cached: 18_500_000_000, output: 153_100_000, requests: 190_900 },
        },
      ],
    }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const path = String(input)
      if (path.includes('/api/token-stats/hourly') || path.includes('/api/token-stats/daily')) return json([])
      return json(unsortedSummary)
    }))
    const user = userEvent.setup()
    render(<UsagePage />)

    const table = await screen.findByRole('table', { name: 'Lifetime model usage' })
    const rowOrder = () => [...table.querySelectorAll('.usage-row-group > .table-row [data-label="Model / alias"] strong')].map((node) => node.textContent)

    expect(within(table).getByRole('columnheader', { name: 'Output' })).toHaveAttribute('aria-sort', 'descending')
    expect(rowOrder()).toEqual(['Top Both', 'Mid Cache High Out', 'High Cache Low Out'])

    await user.click(within(table).getByRole('columnheader', { name: 'Cache hit' }))
    expect(within(table).getByRole('columnheader', { name: 'Cache hit' })).toHaveAttribute('aria-sort', 'descending')
    expect(rowOrder()).toEqual(['Top Both', 'High Cache Low Out', 'Mid Cache High Out'])

    await user.click(within(table).getByRole('columnheader', { name: 'Output' }))
    expect(within(table).getByRole('columnheader', { name: 'Output' })).toHaveAttribute('aria-sort', 'descending')
    expect(rowOrder()).toEqual(['Top Both', 'Mid Cache High Out', 'High Cache Low Out'])

    await user.click(within(table).getByRole('columnheader', { name: 'Output' }))
    expect(within(table).getByRole('columnheader', { name: 'Output' })).toHaveAttribute('aria-sort', 'ascending')
    expect(rowOrder()).toEqual(['High Cache Low Out', 'Mid Cache High Out', 'Top Both'])
  })
})
