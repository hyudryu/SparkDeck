import { useEffect, useMemo, useRef, useState, type CSSProperties, type FormEvent, type ReactNode } from 'react'
import { ArrowDown, ArrowRight, ArrowUp, ArrowUpDown, ChevronDown, ChevronRight, Pencil, RefreshCw, Search, SlidersHorizontal, Square, Trash2, X } from 'lucide-react'
import { api } from '../api/client'
import type { DailyUsagePoint, UsageCounters, UsageGroup, UsageMember, UsagePricing, UsageSummary } from '../api/types'
import { Button, EmptyState, ErrorState, LoadingState, PageHeader, Panel } from '../components/ui'
import { useConfirmDialog } from '../components/useConfirmDialog'
import { useResource } from '../hooks/useResource'

type SortKey = 'model' | 'input' | 'cached' | 'output' | 'requests' | 'speed' | 'cost'
type RangeDays = 7 | 30

const chartColors = ['#4a9eff', '#48c774', '#8c6bff', '#ff626a', '#ff9238', '#4cc9c0', '#d66efd', '#e4c34e']
const modelShareLimit = 7
const usageVariantSuffixPattern = /^(.*?)\s+\[([^[\]]+)\]$/

export function parseUsageModelKey(raw: string): { name: string; variant: string; revision: string } {
  const trimmed = raw.trim()
  if (!trimmed) return { name: '', variant: '', revision: '' }
  let base = trimmed
  let variant = ''
  const match = usageVariantSuffixPattern.exec(trimmed)
  if (match) {
    const candidateBase = match[1].trim()
    const candidateVariant = match[2].trim()
    if (candidateBase && candidateVariant) {
      base = candidateBase
      variant = candidateVariant
    }
  }
  const normalized = base.replace(/\\/g, '/').replace(/\/+$/, '')
  const segments = normalized.split('/').filter(Boolean)
  for (let index = segments.length - 1; index >= 0; index -= 1) {
    const segment = segments[index]
    if (!segment.startsWith('models--')) continue
    const encoded = segment.slice('models--'.length)
    if (!encoded || encoded === '.' || encoded === '..') continue
    const sepIndex = encoded.indexOf('--')
    let repoId: string
    if (sepIndex >= 0) {
      const owner = encoded.slice(0, sepIndex)
      const repo = encoded.slice(sepIndex + 2)
      if (!owner || !repo || owner === '.' || owner === '..' || repo === '.' || repo === '..') continue
      repoId = `${owner}/${repo}`
    } else {
      repoId = encoded
    }
    const isSnapshot = index + 2 < segments.length
      && segments[index + 1] === 'snapshots'
      && Boolean(segments[index + 2])
      && segments[index + 2] !== '.'
      && segments[index + 2] !== '..'
    const isHubRepo = index === segments.length - 1
      && index > 0
      && segments[index - 1] === 'hub'
    if (isSnapshot || isHubRepo) {
      return {
        name: repoId,
        variant,
        revision: isSnapshot ? segments[index + 2] : '',
      }
    }
  }
  return { name: base, variant, revision: '' }
}

export function formatUsageModelName(raw: string): string {
  return parseUsageModelKey(raw).name || raw
}

function usageRowDisplayLabel(row: UsageGroup): string {
  if (row.merge_group) return row.label
  const raw = row.route_target ?? row.models[0] ?? ''
  if (raw && row.label === raw) return formatUsageModelName(raw)
  return row.label
}

function usageRowSubtitle(row: UsageGroup, displayLabel: string): string | null {
  if (row.merge_group) return `${row.models.length} merged models`
  const raw = row.route_target ?? row.models[0] ?? ''
  if (!raw) return null
  const { name, variant } = parseUsageModelKey(raw)
  if (displayLabel !== name) return variant ? `${name} · ${variant}` : name
  return variant || null
}

function usageRowSubtitleMap(rows: UsageGroup[]): Map<string, string | null> {
  const entries = rows.map((row) => {
    const displayLabel = usageRowDisplayLabel(row)
    const baseSubtitle = usageRowSubtitle(row, displayLabel)
    const raw = row.merge_group ? '' : (row.route_target ?? row.models[0] ?? '')
    const revision = raw ? parseUsageModelKey(raw).revision : ''
    return { key: row.key, displayLabel, baseSubtitle, raw, revision, mergeGroup: Boolean(row.merge_group) }
  })

  const pairKey = (label: string, subtitle: string | null) => `${label}\0${subtitle ?? ''}`
  const baseCounts = new Map<string, number>()
  entries.forEach((entry) => {
    const key = pairKey(entry.displayLabel, entry.baseSubtitle)
    baseCounts.set(key, (baseCounts.get(key) ?? 0) + 1)
  })

  const withRevision = entries.map((entry) => {
    if (entry.mergeGroup || (baseCounts.get(pairKey(entry.displayLabel, entry.baseSubtitle)) ?? 0) <= 1) {
      return { ...entry, subtitle: entry.baseSubtitle }
    }
    const shortRev = entry.revision ? entry.revision.slice(0, 8) : ''
    if (!shortRev) return { ...entry, subtitle: entry.baseSubtitle }
    return {
      ...entry,
      subtitle: entry.baseSubtitle ? `${entry.baseSubtitle} · ${shortRev}` : shortRev,
    }
  })

  const revCounts = new Map<string, number>()
  withRevision.forEach((entry) => {
    const key = pairKey(entry.displayLabel, entry.subtitle)
    revCounts.set(key, (revCounts.get(key) ?? 0) + 1)
  })

  return new Map(withRevision.map((entry) => {
    const collides = !entry.mergeGroup
      && Boolean(entry.raw)
      && (revCounts.get(pairKey(entry.displayLabel, entry.subtitle)) ?? 0) > 1
    return [entry.key, collides ? entry.raw : entry.subtitle]
  }))
}
function usageModelLabelMap(models: string[], customLabels?: Map<string, string>): Map<string, string> {
  const uniqueModels = [...new Set(models)]
  const entries = uniqueModels.map((model) => {
    const parsed = parseUsageModelKey(model)
    const base = customLabels?.get(model) || parsed.name || model
    return { model, base, variant: parsed.variant, revision: parsed.revision }
  })
  const baseCounts = new Map<string, number>()
  entries.forEach(({ base }) => baseCounts.set(base, (baseCounts.get(base) ?? 0) + 1))

  const withVariant = entries.map((entry) => {
    if ((baseCounts.get(entry.base) ?? 0) <= 1) return { ...entry, label: entry.base }
    return { ...entry, label: entry.variant ? `${entry.base} (${entry.variant})` : entry.base }
  })
  const variantCounts = new Map<string, number>()
  withVariant.forEach(({ label }) => variantCounts.set(label, (variantCounts.get(label) ?? 0) + 1))

  const withRevision = withVariant.map((entry) => {
    if ((variantCounts.get(entry.label) ?? 0) <= 1) return entry
    const shortRev = entry.revision ? entry.revision.slice(0, 8) : ''
    return { ...entry, label: shortRev ? `${entry.label} · ${shortRev}` : entry.model }
  })
  const finalCounts = new Map<string, number>()
  withRevision.forEach(({ label }) => finalCounts.set(label, (finalCounts.get(label) ?? 0) + 1))

  return new Map(withRevision.map((entry) => [
    entry.model,
    (finalCounts.get(entry.label) ?? 0) > 1 ? entry.model : entry.label,
  ]))
}

function isoDate(value: Date) { return value.toISOString().slice(0, 10) }
function daysAgo(days: number) {
  const value = new Date()
  value.setUTCHours(0, 0, 0, 0)
  value.setUTCDate(value.getUTCDate() - days)
  return isoDate(value)
}
function formatTokens(value = 0) { return Intl.NumberFormat('en', { notation: Math.abs(value) >= 10_000 ? 'compact' : 'standard', maximumFractionDigits: 1 }).format(value) }
function formatCost(value = 0) { return value > 0 ? new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 2 }).format(value) : '--' }
function formatDuration(seconds = 0) {
  if (!Number.isFinite(seconds) || seconds <= 0) return '--'
  if (seconds < 59.95) return `${seconds.toFixed(1)} s`
  if (seconds < 3597) return `${(seconds / 60).toFixed(1)} min`
  return `${(seconds / 3600).toFixed(1)} hr`
}
function inputMisses(row: UsageGroup) { return Math.max(0, Number(row.stats.input_miss ?? row.stats.input - row.stats.cached)) }
function totalTokens(counters?: UsageCounters) { return counters ? Number(counters.input ?? 0) + Number(counters.output ?? 0) : 0 }
function emptyCounters(): UsageCounters { return { input: 0, cached: 0, output: 0, requests: 0 } }

function subtractCounters(current?: UsageCounters, baseline?: UsageCounters): UsageCounters {
  return {
    input: Math.max(0, Number(current?.input ?? 0) - Number(baseline?.input ?? 0)),
    cached: Math.max(0, Number(current?.cached ?? 0) - Number(baseline?.cached ?? 0)),
    output: Math.max(0, Number(current?.output ?? 0) - Number(baseline?.output ?? 0)),
    requests: Math.max(0, Number(current?.requests ?? 0) - Number(baseline?.requests ?? 0)),
  }
}

export function usageMeterDifference(current?: UsageSummary, baseline?: UsageSummary) {
  if (!current || !baseline) return { totals: emptyCounters(), models: [] }
  const modelNames = new Set([...Object.keys(current.models ?? {}), ...Object.keys(baseline.models ?? {})])
  return {
    totals: subtractCounters(current.total, baseline.total),
    models: [...modelNames]
      .map((model) => ({ model, counters: subtractCounters(current.models?.[model], baseline.models?.[model]) }))
      .filter(({ counters }) => totalTokens(counters) > 0 || counters.requests > 0),
  }
}
function sortValue(row: UsageGroup, key: SortKey): string | number {
  if (key === 'model') return usageRowDisplayLabel(row).toLocaleLowerCase()
  if (key === 'input') return inputMisses(row)
  if (key === 'speed') return row.speed?.tok_s ?? -1
  if (key === 'cost') return row.total_cost
  return Number(row.stats[key] ?? 0)
}

const usageColumns: Array<{ key: SortKey; label: string; width: string; hideable: boolean }> = [
  { key: 'model', label: 'Model / alias', width: 'minmax(180px, 1.5fr)', hideable: false },
  { key: 'input', label: 'Input miss', width: 'minmax(78px, .65fr)', hideable: true },
  { key: 'cached', label: 'Cache hit', width: 'minmax(78px, .65fr)', hideable: true },
  { key: 'output', label: 'Output', width: 'minmax(78px, .65fr)', hideable: true },
  { key: 'requests', label: 'Requests', width: 'minmax(78px, .65fr)', hideable: true },
  { key: 'speed', label: 'Avg speed', width: 'minmax(112px, .9fr)', hideable: true },
  { key: 'cost', label: 'Cost', width: 'minmax(80px, .65fr)', hideable: true },
]
const hiddenColumnsStorageKey = 'sparkdeck.usage.hiddenColumns'
const decodeTimeDescription = 'Active wall-clock decode time while at least one stream was generating output. Overlapping streams are not double-counted; prefill time is excluded.'
const speedDescription = 'Aggregate decode throughput: output tokens per second while this model was generating, summed across concurrent requests and nodes, over the most recent output window. Prefill time is excluded.'

export function loadHiddenUsageColumns(): Set<SortKey> {
  try {
    const stored: unknown = JSON.parse(window.localStorage.getItem(hiddenColumnsStorageKey) ?? '[]')
    if (!Array.isArray(stored)) return new Set()
    return new Set(usageColumns.filter((column) => column.hideable && stored.includes(column.key)).map((column) => column.key))
  } catch {
    return new Set()
  }
}

export function filterUsageRows(rows: UsageGroup[], query: string) {
  const terms = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean)
  if (!terms.length) return rows
  return rows.filter((row) => {
    const haystack = [
      usageRowDisplayLabel(row),
      row.label,
      row.merge_group,
      row.route_target,
      row.route_target ? formatUsageModelName(row.route_target) : null,
      ...row.models,
      ...row.models.map((model) => formatUsageModelName(model)),
      ...row.members.flatMap((member) => [
        member.model,
        formatUsageModelName(member.model),
        member.alias,
        member.routed_to,
        member.routed_to ? formatUsageModelName(member.routed_to) : null,
      ]),
    ].filter(Boolean).join('\n').toLocaleLowerCase()
    return terms.every((term) => haystack.includes(term))
  })
}

function usageCell(row: UsageGroup, key: SortKey, subtitleOverride?: string | null): ReactNode {
  const estimated = row.stats.estimated_cached ? '~' : ''
  if (key === 'model') {
    const label = usageRowDisplayLabel(row)
    const subtitle = subtitleOverride === undefined ? usageRowSubtitle(row, label) : subtitleOverride
    return <div role="cell" data-label="Model / alias" key={key}><strong>{label}</strong>{subtitle && <small>{subtitle}</small>}</div>
  }
  if (key === 'input') return <div role="cell" data-label="Input miss" key={key}><strong>{estimated}{formatTokens(inputMisses(row))}</strong></div>
  if (key === 'cached') return <div role="cell" data-label="Cache hit" key={key}><strong>{estimated}{formatTokens(row.stats.cached)}</strong><small>{row.stats.estimated_cached ? `${formatTokens(row.stats.measured_cached)} measured` : 'Measured reuse'}</small></div>
  if (key === 'output') return <div role="cell" data-label="Output" key={key} title={decodeTimeDescription}><strong>{formatTokens(row.stats.output)}</strong><small>{formatDuration(row.stats.decode_time_s ?? row.stats.gen_time_s)} decode</small></div>
  if (key === 'requests') return <div role="cell" data-label="Requests" key={key}>{formatTokens(row.stats.requests)}</div>
  if (key === 'speed') return <div role="cell" data-label="Avg speed" key={key} title={speedDescription}><strong>{row.speed?.tok_s == null ? '--' : `${row.speed.tok_s.toFixed(1)} tok/s`}</strong><small>{row.speed?.legacy ? 'Legacy lifetime average' : row.speed?.tokens ? `Aggregate · last ${formatTokens(row.speed.tokens)} output` : 'No speed samples'}</small></div>
  return <div role="cell" data-label="Cost" key={key}><strong>{formatCost(row.total_cost)}</strong><small>{row.cost_estimated ? 'Includes cache estimate' : 'Recorded pricing'}</small></div>
}

function usageStreaks(points: DailyUsagePoint[]) {
  const active = [...new Set(points.filter((point) => totalTokens(point) > 0).map((point) => point.date))].sort()
  let longest = 0
  let run = 0
  let previous = Number.NaN
  active.forEach((date) => {
    const current = Date.parse(`${date}T00:00:00Z`) / 86_400_000
    run = current === previous + 1 ? run + 1 : 1
    longest = Math.max(longest, run)
    previous = current
  })
  const latest = active.at(-1)
  let current = latest === daysAgo(0) || latest === daysAgo(1) ? 1 : 0
  if (current) for (let index = active.length - 2; index >= 0; index -= 1) {
    if (Date.parse(`${active[index + 1]}T00:00:00Z`) - Date.parse(`${active[index]}T00:00:00Z`) !== 86_400_000) break
    current += 1
  }
  return { activeDays: active.length, current, longest }
}

export function activityHeatmapCalendar(points: DailyUsagePoint[], reference = new Date()) {
  const byDate = new Map(points.map((point) => [point.date, totalTokens(point)]))
  const end = new Date(reference)
  end.setUTCHours(0, 0, 0, 0)
  const start = new Date(end)
  start.setUTCDate(end.getUTCDate() - 364 - end.getUTCDay())
  const cells = Array.from({ length: 371 }, (_, index) => {
    const date = new Date(start); date.setUTCDate(start.getUTCDate() + index)
    const key = isoDate(date); return { date: key, value: byDate.get(key) ?? 0 }
  })
  const months: Array<{ key: string; label: string; column: number }> = []
  let previousMonth = ''
  cells.forEach((cell, index) => {
    const date = new Date(`${cell.date}T00:00:00Z`)
    const key = cell.date.slice(0, 7)
    if (key === previousMonth) return
    previousMonth = key
    months.push({
      key,
      label: date.toLocaleDateString(undefined, { month: 'short', timeZone: 'UTC' }),
      column: Math.floor(index / 7) + 1,
    })
  })
  return { cells, months }
}

function ActivityHeatmap({ points }: { points: DailyUsagePoint[] }) {
  const { cells, months } = activityHeatmapCalendar(points)
  const maximum = Math.max(1, ...cells.map((cell) => cell.value))
  const [hover, setHover] = useState<{ date: string; value: number; x: number; y: number }>()
  return <div className="usage-heatmap-scroll" role="img" aria-label="Daily token activity for the last year" onMouseLeave={() => setHover(undefined)}><div className="usage-heatmap">
    {cells.map((cell) => { const ratio = cell.value / maximum; const level = cell.value === 0 ? 0 : ratio < .08 ? 1 : ratio < .25 ? 2 : ratio < .55 ? 3 : 4; return <span key={cell.date} className={`usage-heatmap-cell level-${level}`} onMouseEnter={(event) => setHover({ date: cell.date, value: cell.value, x: event.clientX, y: event.clientY })} /> })}
  </div><div className="usage-heatmap-months" aria-hidden="true">{months.map((month) => <span key={month.key} style={{ gridColumn: `${month.column} / span 4` }}>{month.label}</span>)}</div><div className="usage-heatmap-scale" aria-hidden="true"><span>Less</span>{[0, 1, 2, 3, 4].map((level) => <i key={level} className={`usage-heatmap-cell level-${level}`} />)}<span>More</span></div>
    {hover && <div className="usage-heatmap-tooltip" style={{ left: Math.min(Math.max(hover.x, 90), window.innerWidth - 90), top: hover.y }}><strong>{formatTokens(hover.value)} tokens</strong><span>{new Date(`${hover.date}T00:00:00Z`).toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' })}</span></div>}
  </div>
}

function TrendChart({ points, range, aliases }: { points: DailyUsagePoint[]; range: RangeDays; aliases?: Map<string, string> }) {
  const dates = Array.from({ length: range }, (_, index) => daysAgo(range - index - 1))
  const byDate = new Map(points.map((point) => [point.date, point]))
  const modelNames = [...new Set(points.flatMap((point) => Object.keys(point.models ?? {})))]
  const names = modelNames.length ? modelNames : ['All models']
  const activeSeries = names.map((name) => ({ key: name, values: dates.map((date) => name === 'All models' ? totalTokens(byDate.get(date)) : totalTokens(byDate.get(date)?.models?.[name])) })).filter((item) => item.values.some(Boolean))
  const labels = usageModelLabelMap(activeSeries.map((item) => item.key), aliases)
  const series = activeSeries.map((item) => ({ ...item, label: item.key === 'All models' ? 'All models' : (labels.get(item.key) ?? item.key) }))
  const maximum = Math.max(1, ...series.flatMap((item) => item.values)); const width = 720; const height = 220
  const x = (index: number) => 16 + index / Math.max(1, dates.length - 1) * (width - 32)
  const y = (value: number) => height - 20 - value / maximum * (height - 42)
  if (!series.length) return <EmptyState title="No activity in this range" description="Daily model trends appear after SparkDeck serves requests." />
  return <div className="usage-trend" role="img" aria-label={`Daily model token trend for the last ${range} days`}><div className="usage-chart-legend">{series.map((item, index) => <span key={item.key} title={item.key !== 'All models' && item.label !== item.key ? item.key : undefined}><i style={{ background: chartColors[index % chartColors.length] }} />{item.label}</span>)}</div><svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
    {[.25, .5, .75].map((ratio) => <line key={ratio} x1="0" x2={width} y1={height * ratio} y2={height * ratio} className="usage-grid-line" />)}
    {series.map((item, index) => <polyline key={item.key} points={item.values.map((value, pointIndex) => `${x(pointIndex)},${y(value)}`).join(' ')} style={{ stroke: chartColors[index % chartColors.length] }} />)}
  </svg><div className="usage-chart-axis"><span>{new Date(`${dates[0]}T00:00:00`).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}</span><span>{new Date(`${dates.at(-1)}T00:00:00`).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}</span></div></div>
}

export function modelShareItems(rows: UsageGroup[]) {
  const activeRows = rows
    .map((row) => ({
      row,
      value: inputMisses(row) + Number(row.stats.cached || 0) + Number(row.stats.output || 0),
      baseLabel: usageRowDisplayLabel(row),
    }))
    .filter((item) => item.value > 0)
  const baseCounts = new Map<string, number>()
  activeRows.forEach(({ baseLabel }) => baseCounts.set(baseLabel, (baseCounts.get(baseLabel) ?? 0) + 1))

  const withVariant = activeRows.map((item) => {
    if (item.row.merge_group || (baseCounts.get(item.baseLabel) ?? 0) <= 1) return { ...item, label: item.baseLabel, revision: '' }
    const parsed = parseUsageModelKey(item.row.route_target ?? item.row.models[0] ?? '')
    return { ...item, label: parsed.variant ? `${item.baseLabel} (${parsed.variant})` : item.baseLabel, revision: parsed.revision }
  })
  const variantCounts = new Map<string, number>()
  withVariant.forEach(({ label }) => variantCounts.set(label, (variantCounts.get(label) ?? 0) + 1))

  const withRevision = withVariant.map((item) => {
    if (item.row.merge_group || (variantCounts.get(item.label) ?? 0) <= 1) return item
    const shortRev = item.revision ? item.revision.slice(0, 8) : ''
    return { ...item, label: shortRev ? `${item.label} · ${shortRev}` : item.label }
  })
  const finalCounts = new Map<string, number>()
  withRevision.forEach(({ label }) => finalCounts.set(label, (finalCounts.get(label) ?? 0) + 1))

  const ranked = withRevision
    .map((item) => {
      const raw = item.row.merge_group ? '' : (item.row.route_target ?? item.row.models[0] ?? '')
      const label = raw && (finalCounts.get(item.label) ?? 0) > 1 ? raw : item.label
      return { key: item.row.key, label, value: item.value }
    })
    .sort((left, right) => right.value - left.value || left.label.localeCompare(right.label, undefined, { numeric: true, sensitivity: 'base' }) || left.key.localeCompare(right.key))
  const values = ranked.slice(0, modelShareLimit)
  const others = ranked.slice(modelShareLimit).reduce((sum, item) => sum + item.value, 0)
  if (others > 0) values.push({ key: 'others', label: 'Others', value: others })
  return values
}

function ModelShare({ rows }: { rows: UsageGroup[] }) {
  const values = modelShareItems(rows)
  const total = values.reduce((sum, item) => sum + item.value, 0)
  const stops = values.map((item, index) => {
    const start = values.slice(0, index).reduce((sum, previous) => sum + previous.value, 0) / total * 100
    const end = start + item.value / total * 100
    return `${chartColors[index % chartColors.length]} ${start}% ${end}%`
  })
  if (!values.length) return <EmptyState title="No model usage" description="Model share appears after token usage is recorded." />
  return <div className="usage-share"><div className="usage-donut" style={{ '--usage-donut': `conic-gradient(${stops.join(',')})` } as CSSProperties}><strong>{formatTokens(total)}</strong><span>tokens</span></div><div className="usage-share-list">{values.map((item, index) => <div key={item.key}><i style={{ background: chartColors[index % chartColors.length] }} /><span><strong>{item.label}</strong><small>{formatTokens(item.value)} tokens</small></span><b>{Math.round(item.value / total * 100)}%</b></div>)}</div></div>
}

type PricingDraft = Record<keyof UsagePricing, string>

const pricingFields: Array<{ key: keyof UsagePricing; label: string }> = [
  { key: 'input_cost_per_1m', label: 'Input price' },
  { key: 'cache_cost_per_1m', label: 'Cached input price' },
  { key: 'output_cost_per_1m', label: 'Output price' },
]

function pricingDraft(pricing?: UsagePricing | null): PricingDraft {
  return {
    input_cost_per_1m: pricing?.input_cost_per_1m == null ? '' : String(pricing.input_cost_per_1m),
    cache_cost_per_1m: pricing?.cache_cost_per_1m == null ? '' : String(pricing.cache_cost_per_1m),
    output_cost_per_1m: pricing?.output_cost_per_1m == null ? '' : String(pricing.output_cost_per_1m),
  }
}

function parsePricing(draft: PricingDraft): UsagePricing | undefined {
  const values = Object.fromEntries(pricingFields.map(({ key }) => {
    const raw = draft[key].trim()
    if (!raw) return [key, null]
    const parsed = Number(raw)
    return [key, Number.isFinite(parsed) && parsed >= 0 ? parsed : Number.NaN]
  })) as unknown as UsagePricing
  return pricingFields.some(({ key }) => Number.isNaN(values[key])) ? undefined : values
}

function pricingMatches(left: UsagePricing, right: UsagePricing) {
  return pricingFields.every(({ key }) => left[key] === right[key])
}

function UsageMemberDetails({ member, busy, onEdit, onErase, onSavePricing }: {
  member: UsageMember
  busy?: string
  onEdit: () => void
  onErase: () => void
  onSavePricing: (pricing: UsagePricing) => Promise<void>
}) {
  const currentPricing = member.pricing ?? {
    input_cost_per_1m: null,
    cache_cost_per_1m: null,
    output_cost_per_1m: null,
  }
  const [baseline, setBaseline] = useState<UsagePricing>(currentPricing)
  const [draft, setDraft] = useState<PricingDraft>(() => pricingDraft(member.pricing))
  useEffect(() => {
    const next = member.pricing ?? {
      input_cost_per_1m: null,
      cache_cost_per_1m: null,
      output_cost_per_1m: null,
    }
    setBaseline(next)
    setDraft(pricingDraft(next))
  }, [member.model, member.pricing])
  const parsed = parsePricing(draft)
  const pricingBusy = busy === `pricing:${member.model}`
  const canEditPricing = Boolean(member.pricing)
  const changed = Boolean(parsed && !pricingMatches(parsed, baseline))
  const savePricing = async (event: FormEvent) => {
    event.preventDefault()
    if (!parsed || !canEditPricing || !changed || pricingBusy) return
    try {
      await onSavePricing(parsed)
      setBaseline(parsed)
      setDraft(pricingDraft(parsed))
    } catch {
      // The parent renders the request error and keeps this draft editable.
    }
  }
  return <div className="usage-member"><div><strong>{member.alias || formatUsageModelName(member.model)}</strong><code>{member.model}</code>{member.routed_to && <small>Displayed under {formatUsageModelName(member.routed_to)}</small>}</div><div className="usage-member-controls"><form className="usage-pricing-form" aria-label={`Pricing for ${member.model}`} onSubmit={(event) => void savePricing(event)}><div className="usage-pricing-fields">{pricingFields.map(({ key, label }) => <label className="field" key={key}><span>{label}</span><input type="number" min="0" step="any" inputMode="decimal" value={draft[key]} disabled={!canEditPricing || pricingBusy} onChange={(event) => setDraft((current) => ({ ...current, [key]: event.target.value }))} aria-label={`${label} for ${member.model}`} placeholder="Not set" /></label>)}</div><div className="usage-pricing-actions"><small>{canEditPricing ? 'Recorded USD per 1M tokens. Blank uses the configured fallback.' : 'Pricing unavailable because no unique deployment is linked to this usage key.'}</small><Button type="submit" variant="primary" disabled={!canEditPricing || !parsed || !changed || pricingBusy}>{pricingBusy ? 'Saving…' : 'Save pricing'}</Button></div></form><div className="row-actions"><Button type="button" variant="tertiary" aria-label={`Edit usage display for ${member.model}`} onClick={onEdit}><Pencil size={14} /> Edit</Button><Button type="button" variant="danger" disabled={busy === `erase:${member.model}`} onClick={onErase}><Trash2 size={14} /> Erase</Button></div></div></div>
}

export function UsagePage() {
  const { confirm, confirmationDialog } = useConfirmDialog()
  const summary = useResource((signal) => api.usage.get(signal))
  const analysis = useResource((signal) => api.usage.analysis(daysAgo(364), daysAgo(0), signal))
  const [range, setRange] = useState<RangeDays>(30)
  const [meterBaseline, setMeterBaseline] = useState<UsageSummary>()
  const [meterCurrent, setMeterCurrent] = useState<UsageSummary>()
  const [meterRunning, setMeterRunning] = useState(false)
  const [meterError, setMeterError] = useState<string>()
  const meterStopping = useRef(false)
  const [sortKey, setSortKey] = useState<SortKey>('output'); const [sortAscending, setSortAscending] = useState(false)
  const [search, setSearch] = useState(''); const [hiddenColumns, setHiddenColumns] = useState<Set<SortKey>>(loadHiddenUsageColumns); const [columnsOpen, setColumnsOpen] = useState(false)
  const columnsMenu = useRef<HTMLDivElement>(null)
  const [expanded, setExpanded] = useState<Set<string>>(new Set()); const [editing, setEditing] = useState<UsageMember>()
  const [alias, setAlias] = useState(''); const [mergeGroup, setMergeGroup] = useState(''); const [routeTo, setRouteTo] = useState(''); const [busy, setBusy] = useState<string>()
  const [routeSource, setRouteSource] = useState(''); const [routeDestination, setRouteDestination] = useState('')
  const [actionError, setActionError] = useState<string>(); const [routeError, setRouteError] = useState<string>(); const [notice, setNotice] = useState<string>()
  const rows = useMemo(() => [...(summary.data?.groups ?? [])].sort((left, right) => { const a = sortValue(left, sortKey); const b = sortValue(right, sortKey); const result = typeof a === 'string' ? a.localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' }) : Number(a) - Number(b); return (result || left.key.localeCompare(right.key)) * (sortAscending ? 1 : -1) }), [sortAscending, sortKey, summary.data?.groups])
  const rowSubtitles = useMemo(() => usageRowSubtitleMap(rows), [rows])
  const filteredRows = useMemo(() => filterUsageRows(rows, search), [rows, search])
  const visibleColumns = usageColumns.filter((column) => !hiddenColumns.has(column.key))
  const columnTemplate = [...visibleColumns.map((column) => column.width), '50px'].join(' ')
  const toggleColumn = (key: SortKey) => setHiddenColumns((current) => {
    const next = new Set(current)
    if (next.has(key)) next.delete(key); else next.add(key)
    try { window.localStorage.setItem(hiddenColumnsStorageKey, JSON.stringify([...next])) } catch { /* Storage unavailable: keep the in-memory choice. */ }
    return next
  })
  useEffect(() => {
    if (!columnsOpen) return
    const close = (event: MouseEvent) => { if (!columnsMenu.current?.contains(event.target as Node)) setColumnsOpen(false) }
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') setColumnsOpen(false) }
    document.addEventListener('mousedown', close); document.addEventListener('keydown', escape)
    return () => { document.removeEventListener('mousedown', close); document.removeEventListener('keydown', escape) }
  }, [columnsOpen])
  const totals = useMemo(() => rows.reduce((value, row) => ({ input: value.input + inputMisses(row), cached: value.cached + Number(row.stats.cached || 0), output: value.output + Number(row.stats.output || 0), requests: value.requests + Number(row.stats.requests || 0), cost: value.cost + Number(row.total_cost || 0) }), { input: 0, cached: 0, output: 0, requests: 0, cost: 0 }), [rows])
  const daily = useMemo(() => analysis.data?.daily ?? [], [analysis.data?.daily]); const streaks = usageStreaks(daily); const peak = Math.max(0, ...daily.map((point) => totalTokens(point)))
  const meter = useMemo(() => usageMeterDifference(meterCurrent, meterBaseline), [meterBaseline, meterCurrent])
  const meterModels = useMemo(() => [...meter.models].sort((left, right) => totalTokens(right.counters) - totalTokens(left.counters) || left.model.localeCompare(right.model, undefined, { numeric: true, sensitivity: 'base' })), [meter.models])
  const meterLabels = useMemo(() => usageModelLabelMap(meterModels.map(({ model }) => model)), [meterModels])
  const memberAliases = useMemo(() => {
    const map = new Map<string, string>()
    summary.data?.groups.forEach((group) => {
      group.members.forEach((member) => {
        if (member.alias) map.set(member.model, member.alias)
      })
    })
    return map
  }, [summary.data?.groups])
  const setSort = (next: SortKey) => { if (next === sortKey) setSortAscending((value) => !value); else { setSortKey(next); setSortAscending(next === 'model') } }
  const reload = () => {
    summary.reload()
    analysis.reload()
  }
  useEffect(() => {
    if (!meterRunning) return
    let active = true
    let controller: AbortController | undefined
    let timer: number | undefined
    const sample = async () => {
      controller = new AbortController()
      try {
        const next = await api.usage.get(controller.signal)
        if (active && !meterStopping.current) {
          setMeterCurrent(next)
          setMeterError(undefined)
        }
      } catch (reason) {
        if (active && !(reason instanceof DOMException && reason.name === 'AbortError')) setMeterError(reason instanceof Error ? reason.message : 'Could not update the token meter')
      } finally {
        controller = undefined
        if (active) timer = window.setTimeout(() => void sample(), 2_000)
      }
    }
    timer = window.setTimeout(() => void sample(), 2_000)
    return () => { active = false; meterStopping.current = false; controller?.abort(); if (timer !== undefined) window.clearTimeout(timer) }
  }, [meterRunning])
  const startMeter = async () => {
    meterStopping.current = false; setBusy('meter:start'); setMeterError(undefined); setNotice(undefined)
    try {
      const baseline = await api.usage.sync()
      setMeterBaseline(baseline); setMeterCurrent(baseline); setMeterRunning(true)
    } catch (reason) { setMeterError(reason instanceof Error ? reason.message : 'Could not start the token meter') } finally { setBusy(undefined) }
  }
  const stopMeter = async () => {
    meterStopping.current = true; setBusy('meter:stop'); setMeterError(undefined)
    try {
      setMeterCurrent(await api.usage.sync())
      setMeterRunning(false)
    } catch (reason) {
      meterStopping.current = false
      setMeterError(reason instanceof Error ? reason.message : 'Could not capture the final token meter reading')
    } finally {
      setBusy(undefined)
    }
  }
  // member.merge_group holds the destination's resolved group for routed
  // sources; only summary.merge_groups carries the source's own setting.
  const beginEdit = (member: UsageMember) => { setEditing(member); setAlias(member.alias ?? ''); setMergeGroup(summary.data?.merge_groups?.[member.model] ?? ''); setRouteTo(summary.data?.routing_rules?.[member.model] ?? ''); setActionError(undefined) }
  const saveDisplay = async (event: FormEvent) => {
    event.preventDefault(); if (!editing) return
    const destination = routeTo.trim(); const currentRoute = summary.data?.routing_rules?.[editing.model]
    const configuredGroup = summary.data?.merge_groups?.[editing.model] ?? ''
    const nextGroup = mergeGroup.trim()
    setBusy(`alias:${editing.model}`); setActionError(undefined)
    try {
      await api.usage.updateAlias(editing.model, alias.trim() || null, nextGroup === configuredGroup ? undefined : nextGroup || null)
      if (!destination && currentRoute) await api.usage.deleteRoute(editing.model)
      else if (destination && destination !== currentRoute) await api.usage.setRoute(editing.model, destination)
      setEditing(undefined); setNotice(`Updated usage display for ${editing.model}.`); summary.reload()
    } catch (reason) { setActionError(reason instanceof Error ? reason.message : 'Could not update the usage display') } finally { setBusy(undefined) }
  }
  const erase = async (model: string) => { if (!await confirm({ title: `Erase usage for ${model}?`, message: 'This removes all lifetime and hourly usage for this model and cannot be undone.', confirmLabel: 'Erase usage', danger: true })) return; setBusy(`erase:${model}`); setActionError(undefined); try { await api.usage.erase(model); setNotice(`Erased usage for ${model}.`); reload() } catch (reason) { setActionError(reason instanceof Error ? reason.message : 'Could not erase model usage') } finally { setBusy(undefined) } }
  const savePricing = async (member: UsageMember, pricing: UsagePricing) => {
    if (!member.pricing) return
    const usageModel = member.pricing_model ?? member.model
    setBusy(`pricing:${member.model}`); setActionError(undefined); setNotice(undefined)
    try {
      if (member.deployment_id) await api.usage.updatePricing(member.deployment_id, pricing)
      else await api.usage.updateUsagePricing(usageModel, pricing)
      setNotice(`Updated recorded pricing for ${member.model}.`); summary.reload()
    } catch (reason) {
      setActionError(reason instanceof Error ? reason.message : 'Could not update recorded pricing')
      throw reason
    } finally { setBusy(undefined) }
  }
  const routeModels = [...new Set([...Object.keys(summary.data?.models ?? {}), ...Object.keys(summary.data?.routing_rules ?? {}), ...Object.values(summary.data?.routing_rules ?? {}), ...(summary.data?.groups ?? []).map((group) => group.route_target).filter((target): target is string => Boolean(target))])].sort()
  const routeLabels = usageModelLabelMap(routeModels)
  const routingRules = Object.entries(summary.data?.routing_rules ?? {}).sort(([left], [right]) => left.localeCompare(right, undefined, { numeric: true, sensitivity: 'base' }))
  const routeOptions = editing ? routeModels.filter((model) => model !== editing.model) : []
  const saveRoute = async (event: FormEvent) => {
    event.preventDefault()
    if (!routeSource || !routeDestination || routeSource === routeDestination) return
    setBusy('route:add'); setActionError(undefined); setRouteError(undefined)
    try {
      await api.usage.setRoute(routeSource, routeDestination)
      setNotice(`Routed ${routeSource} usage to ${routeDestination}.`); setRouteSource(''); setRouteDestination(''); summary.reload()
    } catch (reason) { setRouteError(reason instanceof Error ? reason.message : 'Could not save the routing rule') } finally { setBusy(undefined) }
  }
  const removeRoute = async (source: string) => {
    setBusy(`route:${source}`); setActionError(undefined); setRouteError(undefined)
    try {
      await api.usage.deleteRoute(source)
      setNotice(`Removed the routing rule for ${source}.`)
      if (routeSource === source) setRouteDestination('')
      summary.reload()
    } catch (reason) { setRouteError(reason instanceof Error ? reason.message : 'Could not remove the routing rule') } finally { setBusy(undefined) }
  }

  return <div className="page usage-page"><PageHeader eyebrow="Cluster inference accounting" title="Usage stats" description="Combined token activity and model share from every paired SparkDeck node." actions={<Button onClick={reload}><RefreshCw size={15} /> Refresh</Button>} />
    {actionError && !editing && <p className="inline-error" role="alert">{actionError}</p>}{notice && <p className="inline-success" role="status">{notice}</p>}
    {(summary.loading || analysis.loading) && !summary.data && <LoadingState label="Loading usage stats" />}{summary.error && !summary.data && <ErrorState message={summary.error} onRetry={reload} />}
    {analysis.error && <ErrorState message={`Historical usage: ${analysis.error}`} onRetry={analysis.reload} />}
    {summary.data && <><Panel className="usage-overview-metrics" aria-label="Usage overview"><div><strong>{formatTokens(totals.input + totals.cached + totals.output)}</strong><span>Total tokens</span></div><div><strong>{formatTokens(peak)}</strong><span>Peak day</span></div><div><strong>{streaks.activeDays}</strong><span>Active days</span></div><div><strong>{streaks.current} d</strong><span>Current streak</span></div><div><strong>{streaks.longest} d</strong><span>Longest streak</span></div></Panel>
      <Panel className="usage-activity-panel"><div className="usage-panel-heading"><div><h2>Token activity</h2><p>Daily usage over the last year</p></div></div><ActivityHeatmap points={daily} /></Panel>
      <div className="usage-time-heading"><h2>Time range</h2><div className="segmented-control" aria-label="Usage time range"><button aria-pressed={range === 7} onClick={() => setRange(7)}>Last 7 days</button><button aria-pressed={range === 30} onClick={() => setRange(30)}>Last 30 days</button></div></div>
      <Panel className="usage-trend-panel"><div className="usage-panel-heading"><div><h2>Daily token trend</h2><p>Input and output tokens by model</p></div></div><TrendChart points={daily} range={range} aliases={memberAliases} /></Panel>
      <Panel className="usage-share-panel"><div className="usage-panel-heading"><div><h2>Model usage</h2><p>Lifetime token share by model or alias</p></div></div><ModelShare rows={rows} /></Panel>
      <div className="section-heading usage-accounting-heading"><div><h2>Detailed accounting</h2><p>Aliases, merge groups, and routing rules affect display only; raw counters remain intact.</p></div><div className="usage-table-tools"><label className="usage-search"><Search size={14} aria-hidden="true" /><input type="search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Filter models" aria-label="Search usage models" /></label><div className="usage-columns-menu" ref={columnsMenu}><Button type="button" aria-expanded={columnsOpen} aria-haspopup="true" onClick={() => setColumnsOpen((open) => !open)}><SlidersHorizontal size={14} aria-hidden="true" /> Columns</Button>{columnsOpen && <div className="usage-columns-popover" role="group" aria-label="Visible columns">{usageColumns.filter((column) => column.hideable).map((column) => <label key={column.key}><input type="checkbox" checked={!hiddenColumns.has(column.key)} onChange={() => toggleColumn(column.key)} />{column.label}</label>)}</div>}</div></div></div>
      {!rows.length ? <EmptyState title="No token usage recorded" description="Run a model through any paired SparkDeck node to begin collecting cluster lifetime counters." /> : !filteredRows.length ? <EmptyState title="No matching models" description="No usage rows match this search." /> : <Panel className="table-panel usage-table-panel"><div className="responsive-table usage-table" role="table" aria-label="Lifetime model usage" style={{ '--usage-columns': columnTemplate } as CSSProperties}><div className="table-row table-header" role="row">{visibleColumns.map(({ key, label }) => <button role="columnheader" key={key} title={key === 'speed' ? speedDescription : undefined} onClick={() => setSort(key)} aria-sort={sortKey === key ? (sortAscending ? 'ascending' : 'descending') : 'none'}>{label}<span aria-hidden="true">{sortKey === key ? (sortAscending ? <ArrowUp size={12} /> : <ArrowDown size={12} />) : <ArrowUpDown size={12} />}</span></button>)}<span role="columnheader">Details</span></div>
        {filteredRows.map((row) => { const open = expanded.has(row.key); const displayLabel = usageRowDisplayLabel(row); const subtitle = rowSubtitles.get(row.key) ?? null; return <div className="usage-row-group" key={row.key}><div className="table-row" role="row">{visibleColumns.map((column) => usageCell(row, column.key, subtitle))}<div role="cell" data-label="Details" className="row-actions"><Button variant="tertiary" aria-expanded={open} aria-label={`${open ? 'Hide' : 'Show'} details for ${displayLabel}`} onClick={() => setExpanded((current) => { const next = new Set(current); if (next.has(row.key)) next.delete(row.key); else next.add(row.key); return next })}>{open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}</Button></div></div>
          {open && <div className="usage-members" aria-label={`Models in ${displayLabel}`}>{row.members.map((member) => <UsageMemberDetails key={member.model} member={member} busy={busy} onEdit={() => beginEdit(member)} onErase={() => void erase(member.model)} onSavePricing={(pricing) => savePricing(member, pricing)} />)}</div>}</div> })}</div></Panel>}
      <Panel className="usage-routing-panel" aria-labelledby="usage-routing-title"><div className="usage-panel-heading"><div><h2 id="usage-routing-title">Model routing rules</h2><p>Combine one model's accounting into another without changing the underlying counters.</p></div></div>
        <form className="usage-routing-form" aria-label="Add model routing rule" onSubmit={(event) => void saveRoute(event)}><label className="field"><span>Source model</span><select value={routeSource} disabled={busy?.startsWith('route:')} onChange={(event) => { const source = event.target.value; setRouteSource(source); setRouteDestination(summary.data?.routing_rules?.[source] ?? ''); setRouteError(undefined) }}><option value="">Select a model</option>{routeModels.map((model) => <option key={model} value={model}>{routeLabels.get(model) ?? model}</option>)}</select></label><label className="field"><span>Destination model</span><select value={routeDestination} onChange={(event) => { setRouteDestination(event.target.value); setRouteError(undefined) }} disabled={!routeSource || busy?.startsWith('route:')}><option value="">Select a model</option>{routeModels.filter((model) => model !== routeSource).map((model) => <option key={model} value={model}>{routeLabels.get(model) ?? model}</option>)}</select></label><Button type="submit" variant="primary" disabled={!routeSource || !routeDestination || routeSource === routeDestination || busy?.startsWith('route:')}>{summary.data?.routing_rules?.[routeSource] ? 'Update rule' : 'Add rule'}</Button></form>
        {routeError && <p className="inline-error usage-routing-error" role="alert">{routeError}</p>}
        {routingRules.length ? <ul className="usage-routing-list" aria-label="Current model routing rules">{routingRules.map(([source, destination]) => <li key={source} aria-label={`${source} routes to ${destination}`}><code title={source}>{routeLabels.get(source) ?? source}</code><ArrowRight size={14} aria-hidden="true" /><code title={destination}>{routeLabels.get(destination) ?? destination}</code><Button type="button" variant="tertiary" aria-label={`Remove routing rule for ${source}`} disabled={busy?.startsWith('route:')} onClick={() => void removeRoute(source)}><Trash2 size={14} /> Remove</Button></li>)}</ul> : <p className="usage-routing-empty">No routing rules yet. Add one to combine a source model into a destination model.</p>}
      </Panel>
      <Panel className="usage-meter-panel" aria-label="Token usage meter"><div className="usage-panel-heading usage-meter-heading"><div><h2>Token meter</h2><p>{meterRunning ? 'Measuring tokens used since you pressed Start' : meterBaseline ? 'Measurement stopped — press Start to begin a new interval' : 'Press Start to measure token use during a specific time period'}</p></div><div className="usage-meter-actions"><Button variant="primary" disabled={meterRunning || busy?.startsWith('meter:')} onClick={() => void startMeter()}><RefreshCw size={15} /> {busy === 'meter:start' ? 'Starting…' : 'Start'}</Button><Button variant="danger" disabled={!meterRunning || busy?.startsWith('meter:')} onClick={() => void stopMeter()}><Square size={14} /> {busy === 'meter:stop' ? 'Stopping…' : 'Stop'}</Button></div></div>
        {meterError && <p className="inline-error" role="alert">{meterError}</p>}
        <div className="usage-meter-totals"><div><strong>{formatTokens(totalTokens(meter.totals))}</strong><span>Total tokens</span></div><div><strong>{formatTokens(meter.totals.input)}</strong><span>Input tokens</span></div><div><strong>{formatTokens(meter.totals.cached)}</strong><span>Cached input</span></div><div><strong>{formatTokens(meter.totals.output)}</strong><span>Output tokens</span></div><div><strong>{formatTokens(meter.totals.requests)}</strong><span>Requests</span></div></div>
        {!meterModels.length ? <EmptyState title={meterBaseline ? 'No tokens measured' : 'Meter not started'} description={meterBaseline ? 'Token totals will appear here when models are used during this measurement.' : 'Press Start, use your models, then press Stop to capture the interval.'} /> : <div className="usage-meter-models" role="table" aria-label="Measured usage by model"><div className="usage-meter-model usage-meter-model-header" role="row"><span role="columnheader">Model</span><span role="columnheader">Input</span><span role="columnheader">Output</span><span role="columnheader">Total</span><span role="columnheader">Requests</span></div>{meterModels.map(({ model, counters }) => <div className="usage-meter-model" role="row" key={model}><strong role="cell" title={model}>{meterLabels.get(model) ?? model}</strong><span role="cell" data-label="Input">{formatTokens(counters.input)}</span><span role="cell" data-label="Output">{formatTokens(counters.output)}</span><span role="cell" data-label="Total">{formatTokens(totalTokens(counters))}</span><span role="cell" data-label="Requests">{formatTokens(counters.requests)}</span></div>)}</div>}
      </Panel>
    </>}
    {editing && <div className="modal-backdrop" role="presentation" onMouseDown={(event) => event.target === event.currentTarget && setEditing(undefined)}><section className="modal usage-alias-modal" role="dialog" aria-modal="true" aria-labelledby="usage-alias-title"><div className="modal-heading"><div><p className="eyebrow">Display settings</p><h2 id="usage-alias-title">Edit usage model</h2></div><button className="icon-button" onClick={() => setEditing(undefined)} aria-label="Close dialog"><X size={17} /></button></div><code>{editing.model}</code><form onSubmit={(event) => void saveDisplay(event)}><label className="field"><span>Display alias</span><input maxLength={120} value={alias} onChange={(event) => setAlias(event.target.value)} placeholder="Optional friendly name" /></label><label className="field"><span>Merge group</span><input maxLength={120} value={mergeGroup} onChange={(event) => setMergeGroup(event.target.value)} placeholder="Optional group name" /></label><label className="field"><span>Route usage to</span><input maxLength={512} list="usage-route-destinations" value={routeTo} onChange={(event) => setRouteTo(event.target.value)} placeholder="Leave empty to keep this model's own row" /></label><datalist id="usage-route-destinations">{routeOptions.map((model) => <option key={model} value={model}>{routeLabels.get(model) ?? model}</option>)}</datalist>{actionError && <p className="inline-error" role="alert">{actionError}</p>}<p>Routing forwards this model's usage totals to another model's row and merge groups combine rows; neither rewrites the underlying counters.</p><div className="modal-actions"><Button type="button" onClick={() => setEditing(undefined)}>Cancel</Button><Button type="submit" variant="primary" disabled={busy === `alias:${editing.model}`}>Save usage display</Button></div></form></section></div>}
    {confirmationDialog}
  </div>
}
