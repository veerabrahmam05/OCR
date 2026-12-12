"use client"

import {
  AlertTriangleIcon,
  CheckIcon,
  ChevronRightIcon,
  Loader2Icon,
  PencilIcon,
  Undo2Icon,
  XIcon,
} from "lucide-react"
import { useEffect, useState } from "react"

import { InvoiceChecks } from "@/components/invoice-checks"
import { InvoiceLinks } from "@/components/invoice-links"
import { InvoiceReview } from "@/components/invoice-review"
import { SOURCE_STATUS, SourceDot } from "@/components/status-badges"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { ApiError, api } from "@/lib/api"
import { flattenData, formatValue, sourceFor } from "@/lib/fields"
import type {
  Correction,
  CorrectionValue,
  EmptyField,
  ExtractionResult,
  InvoiceCheck,
  JobDetail,
  Review,
  SourceRef,
  SourceStatus,
} from "@/lib/types"
import { cn } from "@/lib/utils"

type Kind = "string" | "number" | "boolean" | "date"

interface Props {
  jobId: string
  result: ExtractionResult
  corrections: Correction[]
  emptyFields: EmptyField[]
  invoiceChecks?: InvoiceCheck[] | null
  vendor?: JobDetail["vendor"]
  duplicates?: JobDetail["duplicates"]
  review?: Review | null
  selected: SourceRef | null
  onSelect: (source: SourceRef) => void
  onJobChange: (job: JobDetail) => void
}

/**
 * Extracted values with draft editing: changes stay local ("unsaved") until
 * "Save corrections" sends them together; the server applies all or none.
 */
export function DataPanel({
  jobId,
  result,
  corrections,
  emptyFields,
  invoiceChecks,
  vendor,
  duplicates,
  review,
  selected,
  onSelect,
  onJobChange,
}: Props) {
  const rows = flattenData(result.data)
  const counts = countStatuses(result)
  const byField = new Map(corrections.map((c) => [c.field, c]))
  // Approved and rejected invoices are locked: reopen one to change it.
  const locked = !!review && review.status !== "needs_review"

  const [drafts, setDrafts] = useState<Map<string, CorrectionValue>>(new Map())
  const [errors, setErrors] = useState<Map<string, string>>(new Map())
  const [formError, setFormError] = useState<string | null>(null) // an error not tied to one field
  const [editing, setEditing] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [showEmpty, setShowEmpty] = useState(false)
  const [focused, setFocused] = useState<string | null>(null) // a row a check pointed to

  // Bring the row into view once it is rendered (an empty field's section may just have opened).
  useEffect(() => {
    if (!focused) return
    document.getElementById(rowId(focused))?.scrollIntoView({ behavior: "smooth", block: "center" })
    const timer = setTimeout(() => setFocused(null), 2000)
    return () => clearTimeout(timer)
  }, [focused])

  const focusField = (field: string) => {
    if (emptyFields.some((f) => f.field === field)) setShowEmpty(true)
    const source = sourceFor(field, result.sources)
    if (source) onSelect(source)
    setFocused(field)
  }

  // Warn before closing or reloading the tab with unsaved changes.
  useEffect(() => {
    if (!drafts.size) return
    const warn = (e: BeforeUnloadEvent) => e.preventDefault()
    window.addEventListener("beforeunload", warn)
    return () => window.removeEventListener("beforeunload", warn)
  }, [drafts.size])

  const setDraft = (field: string, value: CorrectionValue, saved: unknown) => {
    setDrafts((prev) => {
      const next = new Map(prev)
      if (value === saved) next.delete(field) // back to what is saved: nothing to send
      else next.set(field, value)
      return next
    })
    clearError(field)
  }
  const dropDraft = (field: string) => {
    setDrafts((prev) => {
      const next = new Map(prev)
      next.delete(field)
      return next
    })
    clearError(field)
  }
  const clearError = (field: string) =>
    setErrors((prev) => {
      if (!prev.has(field)) return prev
      const next = new Map(prev)
      next.delete(field)
      return next
    })

  const save = async () => {
    setSaving(true)
    setFormError(null)
    try {
      const job = await api.saveCorrections(
        jobId,
        [...drafts].map(([field, value]) => ({ field, value })),
      )
      onJobChange(job)
      setDrafts(new Map())
      setErrors(new Map())
    } catch (e) {
      const fieldErrors = e instanceof ApiError ? e.fieldErrors() : new Map<string, string>()
      setErrors(fieldErrors)
      setFormError(fieldErrors.size ? null : (e as Error).message)
    } finally {
      setSaving(false)
    }
  }
  const discard = () => {
    setDrafts(new Map())
    setErrors(new Map())
    setFormError(null)
    setEditing(null)
  }

  // Shown while a rejected value is still unfixed; gone once each one is fixed or undone.
  const banner = errors.size ? "Some values were not accepted: fix them and save again." : formError

  const rowProps = (field: string) => ({
    field,
    draft: drafts.has(field) ? { value: drafts.get(field)! } : undefined,
    error: errors.get(field),
    editing: editing === field,
    focused: focused === field,
    locked,
    onEdit: (on: boolean) => setEditing(on ? field : null),
  })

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

      {review && <InvoiceReview jobId={jobId} review={review} hasUnsaved={drafts.size > 0} onJobChange={onJobChange} />}

      {invoiceChecks && (
        <InvoiceChecks checks={invoiceChecks} stale={drafts.size > 0} onFocusField={focusField} />
      )}

      {vendor && (
        <InvoiceLinks
          jobId={jobId}
          vendor={vendor}
          duplicates={duplicates ?? []}
          locked={locked}
          onJobChange={onJobChange}
        />
      )}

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
            const correction = byField.get(row.path)
            return (
              <DataRow
                key={row.path}
                {...rowProps(row.path)}
                saved={row.value}
                kind={kindOf(row.value)}
                source={source}
                correction={correction}
                isSelected={!!source && source === selected}
                onSelect={onSelect}
                onDraft={(v) => setDraft(row.path, v, row.value)}
                onDropDraft={() => dropDraft(row.path)}
                onRevert={() => setDraft(row.path, correction!.original_value as CorrectionValue, row.value)}
              />
            )
          })}
        </div>
      )}

      {emptyFields.length > 0 && (
        <div className="flex flex-col gap-2">
          <button
            type="button"
            onClick={() => setShowEmpty((v) => !v)}
            className="flex items-center gap-1 self-start text-sm text-muted-foreground hover:text-foreground"
          >
            <ChevronRightIcon className={cn("size-4 transition-transform", showEmpty && "rotate-90")} />
            Empty fields ({emptyFields.length})
            {emptyFields.some((f) => drafts.has(f.field)) && (
              <Badge variant="outline" className="ml-1 border-amber-500 text-amber-600">
                unsaved
              </Badge>
            )}
          </button>
          {showEmpty && (
            <>
              <p className="text-xs text-muted-foreground">
                Fields of the schema the model left empty. Fill in any value it missed.
              </p>
              <div className="divide-y rounded-lg border">
                {emptyFields.map((f) => (
                  <DataRow
                    key={f.field}
                    {...rowProps(f.field)}
                    saved={null}
                    kind={f.format === "date" ? "date" : f.type === "boolean" ? "boolean" : f.type === "string" ? "string" : "number"}
                    onDraft={(v) => setDraft(f.field, v, null)}
                    onDropDraft={() => dropDraft(f.field)}
                  />
                ))}
              </div>
            </>
          )}
        </div>
      )}

      {corrections.length > 0 && (
        <p className="text-xs text-muted-foreground">
          {corrections.length} value{corrections.length > 1 ? "s" : ""} corrected by hand. The JSON tab and download
          include saved corrections.
        </p>
      )}

      {(drafts.size > 0 || banner) && (
        <div className="sticky bottom-2 z-10 flex flex-wrap items-center gap-3 rounded-lg border border-amber-500/60 bg-background/95 px-3 py-2 shadow-md backdrop-blur">
          <span className="text-sm">
            {drafts.size} unsaved change{drafts.size === 1 ? "" : "s"}
          </span>
          {banner && <span className="text-xs break-words text-destructive">{banner}</span>}
          <div className="ml-auto flex gap-2">
            <Button variant="outline" size="sm" onClick={discard} disabled={saving}>
              Discard
            </Button>
            <Button size="sm" onClick={save} disabled={saving || drafts.size === 0}>
              {saving && <Loader2Icon className="animate-spin" />} Save corrections
            </Button>
          </div>
        </div>
      )}

      {selected?.verification && <SourceDetail source={selected} />}

      <p className="text-xs text-muted-foreground">
        {result.provider} · {result.model} · {result.chunks} call{result.chunks > 1 ? "s" : ""} ·{" "}
        {result.input_tokens.toLocaleString()} in / {result.output_tokens.toLocaleString()} out tokens
      </p>
    </div>
  )
}

const rowId = (field: string) => `field-${field}`

function kindOf(value: unknown): Kind {
  if (typeof value === "number") return "number"
  if (typeof value === "boolean") return "boolean"
  return "string"
}

interface RowProps {
  field: string
  saved: unknown // the saved value (null for an empty field)
  kind: Kind
  draft?: { value: CorrectionValue }
  error?: string
  editing: boolean
  focused: boolean // briefly highlighted after a check pointed to it
  locked: boolean // the invoice is approved or rejected: values cannot be changed
  source?: SourceRef
  correction?: Correction
  isSelected?: boolean
  onEdit: (on: boolean) => void
  onSelect?: (source: SourceRef) => void
  onDraft: (value: CorrectionValue) => void
  onDropDraft: () => void
  onRevert?: () => void
}

function DataRow(p: RowProps) {
  const shown = p.draft ? p.draft.value : p.saved
  const status: SourceStatus | "unsourced" = p.source?.verification?.status ?? "unsourced"
  const locatable = !!p.source?.verification?.boxes.length
  // The quote need not contain a hand-corrected value: only warn about the model's own values.
  const valueMissing =
    !p.correction && !p.draft && p.source?.field === p.field && p.source.verification?.value_found === false

  return (
    <div
      id={rowId(p.field)}
      className={cn(
        "flex scroll-mt-4 flex-col gap-1 px-3 py-2 text-sm transition-shadow",
        p.isSelected && "bg-muted",
        p.draft && "bg-amber-500/5",
        p.focused && "ring-2 ring-primary/60 ring-inset",
      )}
    >
      <div className="grid grid-cols-[auto_40%_minmax(0,1fr)_auto] items-center gap-3">
        <SourceDot status={p.saved == null ? "unsourced" : status} />
        <span className="truncate font-mono text-xs text-muted-foreground" title={p.field}>
          {p.field}
        </span>
        {p.editing ? (
          <ValueEditor
            initial={shown}
            kind={p.kind}
            onSave={(v) => {
              p.onDraft(v)
              p.onEdit(false)
            }}
            onCancel={() => p.onEdit(false)}
          />
        ) : (
          <>
            <button
              type="button"
              disabled={!locatable}
              onClick={() => p.source && p.onSelect?.(p.source)}
              className={cn(
                "truncate rounded text-left enabled:hover:underline disabled:cursor-default",
                shown == null && "text-muted-foreground",
              )}
              title={locatable ? `${formatValue(shown)} (show on the page)` : undefined}
            >
              {shown == null ? "—" : formatValue(shown)}
            </button>
            <div className="flex items-center gap-1">
              {valueMissing && (
                <Tooltip>
                  <TooltipTrigger render={<span />}>
                    <AlertTriangleIcon className="size-4 text-amber-500" />
                  </TooltipTrigger>
                  <TooltipContent>The value does not appear in the quoted page text: check it on the page.</TooltipContent>
                </Tooltip>
              )}
              {p.draft ? (
                <>
                  <Tooltip>
                    <TooltipTrigger render={<span />}>
                      <Badge variant="outline" className="border-amber-500 text-amber-600">
                        unsaved
                      </Badge>
                    </TooltipTrigger>
                    <TooltipContent>Saved value: {p.saved == null ? "empty" : formatValue(p.saved)}</TooltipContent>
                  </Tooltip>
                  <IconButton label="Undo this change" onClick={p.onDropDraft}>
                    <XIcon />
                  </IconButton>
                </>
              ) : (
                p.correction && (
                  <>
                    <Tooltip>
                      <TooltipTrigger render={<span />}>
                        <Badge variant="secondary">corrected</Badge>
                      </TooltipTrigger>
                      <TooltipContent>
                        Extracted value:{" "}
                        {p.correction.original_value == null ? "empty" : formatValue(p.correction.original_value)}
                      </TooltipContent>
                    </Tooltip>
                    {!p.locked && (
                      <IconButton label="Revert to the extracted value" onClick={() => p.onRevert?.()}>
                        <Undo2Icon />
                      </IconButton>
                    )}
                  </>
                )
              )}
              {!p.locked && (
                <IconButton label={p.saved == null ? "Fill in this value" : "Correct this value"} onClick={() => p.onEdit(true)}>
                  <PencilIcon />
                </IconButton>
              )}
            </div>
          </>
        )}
      </div>
      {p.error && <p className="pl-6 text-xs break-words text-destructive">{p.error}</p>}
    </div>
  )
}

function IconButton({ label, onClick, children }: { label: string; onClick: () => void; children: React.ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger render={<Button variant="ghost" size="icon-xs" onClick={onClick} aria-label={label} />}>
        {children}
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  )
}

interface EditorProps {
  initial: unknown
  kind: Kind
  onSave: (value: CorrectionValue) => void
  onCancel: () => void
}

function ValueEditor({ initial, kind, onSave, onCancel }: EditorProps) {
  const [text, setText] = useState(initial == null ? "" : String(initial))
  const [flag, setFlag] = useState(initial === true)
  const empty = kind !== "boolean" && !text.trim()

  const submit = () => {
    if (kind === "boolean") return onSave(flag)
    const trimmed = text.trim()
    if (!trimmed) return
    // Numbers go as numbers; anything unparsable is sent as typed, for the server to reject.
    const n = Number(trimmed.replace(/,/g, ""))
    onSave(kind === "number" && Number.isFinite(n) ? n : trimmed)
  }

  return (
    <div className="col-span-2 flex items-center gap-1">
      {kind === "boolean" ? (
        <label className="flex flex-1 items-center gap-2">
          <Switch checked={flag} onCheckedChange={setFlag} />
          {flag ? "yes" : "no"}
        </label>
      ) : (
        <Input
          autoFocus
          type={kind === "date" ? "date" : "text"}
          value={text}
          inputMode={kind === "number" ? "decimal" : undefined}
          aria-label="Value"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") submit()
            if (e.key === "Escape") onCancel()
          }}
          className="h-7"
        />
      )}
      <Button variant="ghost" size="icon-xs" disabled={empty} onClick={submit} aria-label="Keep this change">
        <CheckIcon />
      </Button>
      <Button variant="ghost" size="icon-xs" onClick={onCancel} aria-label="Cancel">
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
