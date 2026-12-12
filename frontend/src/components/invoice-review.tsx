"use client"

import { CheckIcon, ChevronRightIcon, Loader2Icon, LockIcon, XIcon } from "lucide-react"
import { useState } from "react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { api } from "@/lib/api"
import { formatValue } from "@/lib/fields"
import type { InvoiceEvent, JobDetail, Review, ReviewStatus } from "@/lib/types"
import { cn } from "@/lib/utils"

export const REVIEW_STATUS: Record<ReviewStatus, { label: string; className: string }> = {
  needs_review: { label: "needs review", className: "border-amber-500 text-amber-600" },
  approved: { label: "approved", className: "border-emerald-600 text-emerald-600" },
  rejected: { label: "rejected", className: "border-destructive text-destructive" },
  exported: { label: "exported", className: "border-sky-600 text-sky-600" },
}

interface Props {
  jobId: string
  review: Review
  /** Edits are unsaved: the checks and blockers describe the saved values only. */
  hasUnsaved: boolean
  onJobChange: (job: JobDetail) => void
}

type Asking = null | "override" | "reject"

/** Approve, reject or reopen an invoice, and its history. */
export function InvoiceReview({ jobId, review, hasUnsaved, onJobChange }: Props) {
  const [asking, setAsking] = useState<Asking>(null)
  const [text, setText] = useState("")
  const [busy, setBusy] = useState(false)
  const [showHistory, setShowHistory] = useState(false)
  const waiting = review.status === "needs_review"

  async function run(action: () => Promise<JobDetail>) {
    setBusy(true)
    try {
      onJobChange(await action())
      setAsking(null)
      setText("")
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const approve = () => {
    if (review.blockers.length > 0 && asking !== "override") return setAsking("override")
    return run(() => api.approve(jobId, text.trim() || undefined))
  }

  return (
    <div className="flex flex-col gap-2 rounded-lg border px-3 py-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
        <span className="font-medium">Review</span>
        <Badge variant="outline" className={REVIEW_STATUS[review.status].className}>
          {REVIEW_STATUS[review.status].label}
        </Badge>
        {review.decided_at && (
          <span className="text-xs text-muted-foreground">{new Date(review.decided_at).toLocaleString()}</span>
        )}
        <div className="ml-auto flex gap-2">
          {waiting ? (
            <>
              <Button variant="outline" size="xs" disabled={busy} onClick={() => setAsking(asking === "reject" ? null : "reject")}>
                <XIcon /> Reject
              </Button>
              <Button size="xs" disabled={busy || hasUnsaved || asking === "override"} onClick={approve}>
                {busy && asking === null ? <Loader2Icon className="animate-spin" /> : <CheckIcon />}
                {review.blockers.length > 0 ? "Approve anyway…" : "Approve"}
              </Button>
            </>
          ) : review.status !== "exported" && (
            <Button variant="outline" size="xs" disabled={busy} onClick={() => run(() => api.reopen(jobId))}>
              Reopen
            </Button>
          )}
        </div>
      </div>

      {waiting && hasUnsaved && (
        <p className="text-xs text-amber-600">Save or discard your changes before deciding: they are not checked yet.</p>
      )}

      {!waiting && (
        <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <LockIcon className="size-3" />{" "}
          {review.status === "exported"
            ? "Locked: this invoice was exported and can no longer be changed."
            : "Locked: reopen the invoice to change its values, vendor or duplicates."}
        </p>
      )}
      {review.note && (
        <p className="text-xs">
          <span className="text-muted-foreground">{review.status === "rejected" ? "Reason: " : "Approved anyway: "}</span>
          {review.note}
        </p>
      )}

      {waiting && review.blockers.length > 0 && (
        <ul className="list-disc pl-5 text-xs text-destructive">
          {review.blockers.map((b, i) => (
            <li key={i}>{b.message}</li>
          ))}
        </ul>
      )}

      {asking && (
        <div className="flex flex-col gap-2">
          <Textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={2000}
            className="min-h-16 text-sm"
            placeholder={asking === "reject" ? "Why is this invoice rejected?" : "Why approve despite the problems above?"}
            aria-label={asking === "reject" ? "Reason for rejecting" : "Reason for approving anyway"}
          />
          <div className="flex gap-2">
            <Button
              size="xs"
              variant={asking === "reject" ? "destructive" : "default"}
              disabled={busy || !text.trim()}
              onClick={() => (asking === "reject" ? run(() => api.reject(jobId, text.trim())) : approve())}
            >
              {busy && <Loader2Icon className="animate-spin" />}
              {asking === "reject" ? "Reject invoice" : "Approve anyway"}
            </Button>
            <Button size="xs" variant="ghost" disabled={busy} onClick={() => setAsking(null)}>
              Cancel
            </Button>
          </div>
        </div>
      )}

      <button
        type="button"
        onClick={() => setShowHistory((v) => !v)}
        className="flex items-center gap-1 self-start text-xs text-muted-foreground hover:text-foreground"
      >
        <ChevronRightIcon className={cn("size-3.5 transition-transform", showHistory && "rotate-90")} />
        History ({review.events.length})
      </button>
      {showHistory && (
        <ol className="flex flex-col gap-1 border-l pl-3 text-xs">
          {[...review.events].reverse().map((e, i) => (
            <li key={i} className="flex flex-wrap gap-x-2">
              <span className="text-muted-foreground tabular-nums">{new Date(e.created_at).toLocaleString()}</span>
              <span className="min-w-0 break-words">{describe(e)}</span>
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}

const show = (value: unknown) => (value == null ? "empty" : formatValue(value))

/** One line for an event in the history. */
export function describe(e: InvoiceEvent): string {
  const d = e.detail
  const note = typeof d.note === "string" ? d.note : null
  switch (e.kind) {
    case "extracted":
      return "Extracted"
    case "corrected": {
      const changes = (d.changes as { field: string; from: unknown; to: unknown }[] | undefined) ?? []
      return changes.length
        ? `Corrected ${changes.map((c) => `${c.field}: ${show(c.from)} → ${show(c.to)}`).join("; ")}`
        : "Corrected"
    }
    case "vendor_changed":
      return `Vendor set to ${String(d.vendor ?? "none")}`
    case "duplicate_dismissed":
      return `Marked ${String(d.other ?? "another invoice")} as not a duplicate`
    case "duplicate_restored":
      return `Took back "not a duplicate" for ${String(d.other ?? "another invoice")}`
    case "approved": {
      const overrode = (d.overrode as string[] | undefined)?.length ?? 0
      return overrode ? `Approved despite ${overrode} problem${overrode > 1 ? "s" : ""}: ${note}` : "Approved"
    }
    case "rejected":
      return `Rejected: ${note}`
    case "exported":
      return `Exported (export #${String(d.export ?? "?")})`
    case "reopened":
      return "Reopened"
    default:
      return e.kind
  }
}
