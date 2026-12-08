"use client"

import { AlertTriangleIcon, CheckIcon, ChevronRightIcon, CircleSlashIcon, XIcon } from "lucide-react"
import { useState } from "react"

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { InvoiceCheck } from "@/lib/types"
import { cn } from "@/lib/utils"

interface Props {
  checks: InvoiceCheck[]
  /** True while edits are unsaved: the checks still describe the saved values. */
  stale: boolean
  onFocusField: (field: string) => void
}

/** Invoice consistency checks; each problem links to the fields involved. */
export function InvoiceChecks({ checks, stale, onFocusField }: Props) {
  const failed = checks.filter((c) => c.status === "failed")
  const errors = failed.filter((c) => c.severity === "error").length
  const warnings = failed.length - errors
  const [showAll, setShowAll] = useState(false)
  const shown = showAll ? checks : failed

  return (
    <div
      className={cn(
        "flex flex-col gap-2 rounded-lg border px-3 py-2",
        errors ? "border-destructive/40 bg-destructive/5" : warnings ? "border-amber-500/40 bg-amber-500/5" : "",
      )}
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
        <span className="font-medium">Invoice checks</span>
        <span className="text-xs text-muted-foreground">
          {failed.length === 0
            ? `All ${checks.filter((c) => c.status === "passed").length} checks that could run passed`
            : [errors && `${errors} failed`, warnings && `${warnings} warning${warnings > 1 ? "s" : ""}`]
                .filter(Boolean)
                .join(" · ")}
        </span>
        <button
          type="button"
          onClick={() => setShowAll((v) => !v)}
          className="ml-auto flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
        >
          <ChevronRightIcon className={cn("size-3.5 transition-transform", showAll && "rotate-90")} />
          {showAll ? "Show problems only" : `Show all ${checks.length}`}
        </button>
      </div>

      {stale && (
        <p className="text-xs text-amber-600">Checks use the saved values. Save your changes to check them again.</p>
      )}

      {shown.length > 0 && (
        <ul className="flex flex-col gap-1.5">
          {shown.map((c) => (
            <li key={c.code} className="flex gap-2 text-sm">
              <CheckIconFor check={c} />
              <div className="flex min-w-0 flex-col gap-1">
                <span className={cn(c.status !== "failed" && "text-muted-foreground")}>{c.label}</span>
                {c.status === "skipped" && c.note && <span className="text-xs text-muted-foreground">{c.note}</span>}
                {c.problems.map((p, i) => (
                  <div key={i} className="flex flex-col gap-1">
                    <span className="text-xs">{p.message}</span>
                    <div className="flex flex-wrap gap-1">
                      {p.fields.map((f) => (
                        <button
                          key={f}
                          type="button"
                          onClick={() => onFocusField(f)}
                          className="rounded border bg-background px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground hover:border-foreground/40 hover:text-foreground"
                          title="Show this field"
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function CheckIconFor({ check }: { check: InvoiceCheck }) {
  const [Icon, color, hint] =
    check.status === "passed"
      ? [CheckIcon, "text-emerald-600", "Passed"]
      : check.status === "skipped"
        ? [CircleSlashIcon, "text-muted-foreground", "Skipped: the values it needs are missing"]
        : check.severity === "error"
          ? [XIcon, "text-destructive", "Failed"]
          : [AlertTriangleIcon, "text-amber-500", "Warning"]
  return (
    <Tooltip>
      <TooltipTrigger render={<span className="mt-0.5 shrink-0" />}>
        <Icon className={cn("size-4", color)} />
      </TooltipTrigger>
      <TooltipContent>{hint}</TooltipContent>
    </Tooltip>
  )
}
