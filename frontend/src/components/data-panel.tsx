"use client"

import { AlertTriangleIcon, CheckIcon, Loader2Icon, PencilIcon, Undo2Icon, XIcon } from "lucide-react"
import { useState } from "react"

import { SOURCE_STATUS, SourceDot } from "@/components/status-badges"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { api } from "@/lib/api"
import { flattenData, formatValue, sourceFor, type FieldRow } from "@/lib/fields"
import type { Correction, CorrectionValue, ExtractionResult, JobDetail, SourceRef, SourceStatus } from "@/lib/types"
import { cn } from "@/lib/utils"

interface Props {
  jobId: string
  result: ExtractionResult
  corrections: Correction[]
  selected: SourceRef | null
  onSelect: (source: SourceRef) => void
  onJobChange: (job: JobDetail) => void
}

export function DataPanel({ jobId, result, corrections, selected, onSelect, onJobChange }: Props) {
  const rows = flattenData(result.data)
  const counts = countStatuses(result)
  const byField = new Map(corrections.map((c) => [c.field, c]))
  const [editing, setEditing] = useState<string | null>(null)

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        {Object.entries(counts).map(([status, n]) => (
          <Tooltip key={status}>
            <TooltipTrigger render={<span className="flex cursor-default items-center gap-1.5" />}>
              <SourceDot status={status as SourceStatus | "unsourced"} />
              {n} {SOURCE_STATUS[status as SourceStatus | "unsourced"].label.toLowerCase()}
            </TooltipTrigger>
            <TooltipContent>{SOURCE_STATUS[status as SourceStatus | "unsourced"].hint}</TooltipContent>
          </Tooltip>
        ))}
      </div>

      {result.conflicts.length > 0 && (
        <Alert>
          <AlertTriangleIcon />
          <AlertTitle>Different values in different parts of the document</AlertTitle>
          <AlertDescription>
            <ul className="list-disc pl-4">
              {result.conflicts.map((c) => (
                <li key={c.field}>
                  <code>{c.field}</code>:{" "}
                  {c.values.map((v, i) => `${formatValue(v)} (pages ${c.pages[i]?.join(", ") || "?"})`).join(" vs ")}
                  . The first value was kept.
                </li>
              ))}
            </ul>
          </AlertDescription>
        </Alert>
      )}

      {result.warnings.length > 0 && (
        <Alert>
          <AlertTriangleIcon />
          <AlertTitle>Warnings</AlertTitle>
          <AlertDescription>
            <ul className="list-disc pl-4">
              {result.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </AlertDescription>
        </Alert>
      )}

      {rows.length === 0 ? (
        <p className="text-sm text-muted-foreground">The model found no values for this request.</p>
      ) : (
        <div className="divide-y rounded-lg border">
          {rows.map((row) => {
            const source = sourceFor(row.path, result.sources)
            return (
              <DataRow
                key={row.path}
                jobId={jobId}
                row={row}
                source={source}
                correction={byField.get(row.path)}
                isSelected={!!source && source === selected}
                editing={editing === row.path}
                onEdit={(on) => setEditing(on ? row.path : null)}
                onSelect={onSelect}
                onJobChange={onJobChange}
              />
            )
          })}
        </div>
      )}

      {corrections.length > 0 && (
        <p className="text-xs text-muted-foreground">
          {corrections.length} value{corrections.length > 1 ? "s" : ""} corrected by hand. The JSON tab and download
          include the corrections.
        </p>
      )}

      {selected?.verification && <SourceDetail source={selected} />}

      <p className="text-xs text-muted-foreground">
        {result.provider} · {result.model} · {result.chunks} call{result.chunks > 1 ? "s" : ""} ·{" "}
        {result.input_tokens.toLocaleString()} in / {result.output_tokens.toLocaleString()} out tokens
      </p>
    </div>
  )
}

interface RowProps {
  jobId: string
  row: FieldRow
  source: SourceRef | undefined
  correction: Correction | undefined
  isSelected: boolean
  editing: boolean
  onEdit: (on: boolean) => void
  onSelect: (source: SourceRef) => void
  onJobChange: (job: JobDetail) => void
}

function DataRow({ jobId, row, source, correction, isSelected, editing, onEdit, onSelect, onJobChange }: RowProps) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const status: SourceStatus | "unsourced" = source?.verification?.status ?? "unsourced"
  const locatable = !!source?.verification?.boxes.length
  // The quote need not contain a hand-corrected value: only warn about the model's own values.
  const valueMissing = !correction && source?.field === row.path && source.verification?.value_found === false

  const run = async (call: () => Promise<JobDetail>) => {
    setBusy(true)
    setError(null)
    try {
      onJobChange(await call())
      onEdit(false)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const save = (value: CorrectionValue) => run(() => api.correct(jobId, row.path, value))
  const revert = () => run(() => api.revertCorrection(jobId, row.path))

  return (
    <div className={cn("flex flex-col gap-1 px-3 py-2 text-sm", isSelected && "bg-muted")}>
      <div className="grid grid-cols-[auto_minmax(0,2fr)_minmax(0,3fr)_auto] items-center gap-3">
        <SourceDot status={status} />
        <span className="truncate font-mono text-xs text-muted-foreground" title={row.path}>
          {row.path}
        </span>
        {editing ? (
          <ValueEditor
            initial={row.value}
            busy={busy}
            onSave={save}
            onCancel={() => {
              setError(null)
              onEdit(false)
            }}
          />
        ) : (
          <>
            <button
              type="button"
              disabled={!locatable}
              onClick={() => source && onSelect(source)}
              className="truncate rounded text-left enabled:hover:underline disabled:cursor-default"
              title={locatable ? `${formatValue(row.value)} (show on the page)` : formatValue(row.value)}
            >
              {formatValue(row.value)}
            </button>
            <div className="flex items-center gap-1">
              {valueMissing && (
                <Tooltip>
                  <TooltipTrigger render={<span />}>
                    <AlertTriangleIcon className="size-4 text-amber-500" />
                  </TooltipTrigger>
                  <TooltipContent>
                    The value does not appear in the quoted page text: check it on the page.
                  </TooltipContent>
                </Tooltip>
              )}
              {correction && (
                <>
                  <Tooltip>
                    <TooltipTrigger render={<span />}>
                      <Badge variant="secondary">corrected</Badge>
                    </TooltipTrigger>
                    <TooltipContent>Extracted value: {formatValue(correction.original_value)}</TooltipContent>
                  </Tooltip>
                  <Tooltip>
                    <TooltipTrigger
                      render={
                        <Button variant="ghost" size="icon-xs" disabled={busy} onClick={revert} aria-label="Revert" />
                      }
                    >
                      {busy ? <Loader2Icon className="animate-spin" /> : <Undo2Icon />}
                    </TooltipTrigger>
                    <TooltipContent>Revert to the extracted value</TooltipContent>
                  </Tooltip>
                </>
              )}
              <Tooltip>
                <TooltipTrigger
                  render={<Button variant="ghost" size="icon-xs" onClick={() => onEdit(true)} aria-label="Edit" />}
                >
                  <PencilIcon />
                </TooltipTrigger>
                <TooltipContent>Correct this value</TooltipContent>
              </Tooltip>
            </div>
          </>
        )}
      </div>
      {error && <p className="pl-6 text-xs break-words text-destructive">{error}</p>}
    </div>
  )
}

interface EditorProps {
  initial: unknown
  busy: boolean
  onSave: (value: CorrectionValue) => void
  onCancel: () => void
}

function ValueEditor({ initial, busy, onSave, onCancel }: EditorProps) {
  const [text, setText] = useState(String(initial))
  const [flag, setFlag] = useState(initial === true)
  const isBool = typeof initial === "boolean"
  const isNumber = typeof initial === "number"
  const empty = !isBool && !text.trim()

  const submit = () => {
    if (busy) return
    if (isBool) return onSave(flag)
    const trimmed = text.trim()
    if (!trimmed) return
    // Numbers go as numbers; anything unparsable is sent as typed, for the server to reject.
    const n = Number(trimmed.replace(/,/g, ""))
    onSave(isNumber && Number.isFinite(n) ? n : trimmed)
  }

  return (
    <div className="col-span-2 flex items-center gap-1">
      {isBool ? (
        <label className="flex flex-1 items-center gap-2">
          <Switch checked={flag} onCheckedChange={setFlag} />
          {flag ? "yes" : "no"}
        </label>
      ) : (
        <Input
          autoFocus
          value={text}
          inputMode={isNumber ? "decimal" : undefined}
          aria-label="Corrected value"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") submit()
            if (e.key === "Escape") onCancel()
          }}
          className="h-7"
        />
      )}
      <Button variant="ghost" size="icon-xs" disabled={busy || empty} onClick={submit} aria-label="Save">
        {busy ? <Loader2Icon className="animate-spin" /> : <CheckIcon />}
      </Button>
      <Button variant="ghost" size="icon-xs" disabled={busy} onClick={onCancel} aria-label="Cancel">
        <XIcon />
      </Button>
    </div>
  )
}

function SourceDetail({ source }: { source: SourceRef }) {
  const v = source.verification!
  return (
    <div className="rounded-lg border bg-muted/30 p-3 text-sm">
      <div className="mb-2 flex items-center gap-2">
        <SourceDot status={v.status} />
        <span className="font-medium">{SOURCE_STATUS[v.status].label}</span>
        {v.status === "fuzzy" && <span className="text-muted-foreground">similarity {(v.score * 100).toFixed(0)}%</span>}
        <span className="text-muted-foreground">
          · page {v.page ?? source.page}
          {v.status === "wrong_page" && ` (model cited page ${source.page})`}
        </span>
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
        <dt className="text-muted-foreground">Model quote</dt>
        <dd className="font-mono text-xs">{source.quote}</dd>
        {v.matched_text && (
          <>
            <dt className="text-muted-foreground">Page text</dt>
            <dd className="font-mono text-xs">{v.matched_text}</dd>
          </>
        )}
      </dl>
    </div>
  )
}

function countStatuses(result: ExtractionResult): Partial<Record<SourceStatus | "unsourced", number>> {
  const counts: Partial<Record<SourceStatus | "unsourced", number>> = {}
  for (const s of result.sources) {
    const k = s.verification?.status
    if (k) counts[k] = (counts[k] ?? 0) + 1
  }
  if (result.unsourced_fields.length) counts.unsourced = result.unsourced_fields.length
  return counts
}
