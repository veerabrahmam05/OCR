"use client"

import { CheckIcon, Loader2Icon } from "lucide-react"
import Link from "next/link"
import { useEffect, useState } from "react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { api } from "@/lib/api"
import type { Duplicate, DuplicateLevel, JobDetail, VendorLink, VendorSummary } from "@/lib/types"
import { cn } from "@/lib/utils"

interface Props {
  jobId: string
  vendor: VendorLink
  duplicates: Duplicate[]
  /** Approved or rejected: nothing here can be changed until the invoice is reopened. */
  locked: boolean
  onJobChange: (job: JobDetail) => void
}

/** Who an invoice is from, and other invoices that look like it. */
export function InvoiceLinks({ jobId, vendor, duplicates, locked, onJobChange }: Props) {
  return (
    <>
      <VendorPanel jobId={jobId} link={vendor} locked={locked} onJobChange={onJobChange} />
      {duplicates.length > 0 && (
        <DuplicatePanel jobId={jobId} duplicates={duplicates} locked={locked} onJobChange={onJobChange} />
      )}
    </>
  )
}

function VendorPanel({
  jobId,
  link,
  locked,
  onJobChange,
}: {
  jobId: string
  link: VendorLink
  locked: boolean
  onJobChange: Props["onJobChange"]
}) {
  const [busy, setBusy] = useState(false)
  const [changing, setChanging] = useState(false)

  async function choose(choice: { vendor_id: number } | { name: string }) {
    setBusy(true)
    try {
      onJobChange(await api.setVendor(jobId, choice))
      setChanging(false)
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const { vendor, suggestion } = link
  return (
    <div className="flex flex-col gap-2 rounded-lg border px-3 py-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
        <span className="font-medium">Vendor</span>
        {vendor ? (
          <>
            <Link href={`/vendors/${vendor.id}`} className="min-w-0 truncate hover:underline">
              {vendor.name}
            </Link>
            {vendor.tax_id && <span className="font-mono text-xs text-muted-foreground">{vendor.tax_id}</span>}
            {link.confirmed ? (
              <Badge variant="secondary">confirmed</Badge>
            ) : (
              <Badge variant="outline" className="border-amber-500 text-amber-600">
                matched automatically
              </Badge>
            )}
          </>
        ) : (
          <span className="text-xs text-muted-foreground">No seller name or tax ID was found on the invoice.</span>
        )}
        <div className={cn("ml-auto flex gap-2", locked && "hidden")}>
          {vendor && !link.confirmed && (
            <Button variant="outline" size="xs" disabled={busy} onClick={() => choose({ vendor_id: vendor.id })}>
              {busy ? <Loader2Icon className="animate-spin" /> : <CheckIcon />} Confirm
            </Button>
          )}
          <Button variant="ghost" size="xs" onClick={() => setChanging((v) => !v)}>
            {changing ? "Cancel" : vendor ? "Change" : "Choose"}
          </Button>
        </div>
      </div>

      {!locked && suggestion && suggestion.id !== vendor?.id && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          Similar vendor: <span className="text-foreground">{suggestion.name}</span>. The same company?
          <Button variant="outline" size="xs" disabled={busy} onClick={() => choose({ vendor_id: suggestion.id })}>
            Use {suggestion.name}
          </Button>
        </div>
      )}

      {!locked && changing && <VendorEditor current={vendor?.id} busy={busy} onChoose={choose} />}
    </div>
  )
}

function VendorEditor({
  current,
  busy,
  onChoose,
}: {
  current?: number
  busy: boolean
  onChoose: (choice: { vendor_id: number } | { name: string }) => void
}) {
  const [vendors, setVendors] = useState<VendorSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [picked, setPicked] = useState<string | null>(null)
  const [name, setName] = useState("")

  useEffect(() => {
    let current = true // ignore the answer if the editor closed meanwhile
    api.vendors().then(
      (list) => current && setVendors(list),
      (e: Error) => current && setError(e.message),
    )
    return () => {
      current = false
    }
  }, [])

  const others = (vendors ?? []).filter((v) => v.id !== current)
  return (
    <div className="flex flex-col gap-2 border-t pt-2">
      <div className="flex flex-wrap items-center gap-2">
        <Select
          value={picked}
          onValueChange={(v) => setPicked(v)}
          items={Object.fromEntries(others.map((v) => [String(v.id), v.name]))}
        >
          <SelectTrigger className="w-64" aria-label="Existing vendor">
            <SelectValue placeholder={vendors ? "An existing vendor" : "Loading vendors…"} />
          </SelectTrigger>
          <SelectContent>
            {others.map((v) => (
              <SelectItem key={v.id} value={String(v.id)}>
                {v.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button size="xs" disabled={busy || !picked} onClick={() => picked && onChoose({ vendor_id: Number(picked) })}>
          Use this vendor
        </Button>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Or a new vendor's name"
          className="w-64"
          maxLength={300}
        />
        <Button size="xs" variant="outline" disabled={busy || !name.trim()} onClick={() => onChoose({ name: name.trim() })}>
          Create vendor
        </Button>
      </div>
      {error && <p className="text-xs text-destructive">{error}</p>}
    </div>
  )
}

const LEVELS: Record<DuplicateLevel, { label: string; className: string }> = {
  exact: { label: "duplicate", className: "border-destructive text-destructive" },
  likely: { label: "likely duplicate", className: "border-amber-500 text-amber-600" },
  possible: { label: "possible duplicate", className: "" },
}

function DuplicatePanel({
  jobId,
  duplicates,
  locked,
  onJobChange,
}: {
  jobId: string
  duplicates: Duplicate[]
  locked: boolean
  onJobChange: Props["onJobChange"]
}) {
  const [busy, setBusy] = useState<string | null>(null)
  const open = duplicates.filter((d) => !d.dismissed)
  const strongest = open[0]?.level

  async function dismiss(other: string, dismissed: boolean) {
    setBusy(other)
    try {
      onJobChange(await api.setDuplicateDismissed(jobId, other, dismissed))
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  return (
    <div
      className={cn(
        "flex flex-col gap-2 rounded-lg border px-3 py-2",
        strongest === "exact" && "border-destructive/40 bg-destructive/5",
        (strongest === "likely" || strongest === "possible") && "border-amber-500/40 bg-amber-500/5",
      )}
    >
      <div className="flex items-baseline gap-3 text-sm">
        <span className="font-medium">Similar invoices</span>
        <span className="text-xs text-muted-foreground">
          {open.length ? `${open.length} to look at` : "All marked as not duplicates"}
        </span>
      </div>
      <ul className="flex flex-col gap-2">
        {duplicates.map((d) => (
          <li key={d.job_id} className={cn("flex flex-col gap-1 text-sm", d.dismissed && "opacity-60")}>
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline" className={LEVELS[d.level].className}>
                {LEVELS[d.level].label}
              </Badge>
              <Link href={`/jobs/${d.job_id}`} className="min-w-0 truncate hover:underline">
                {d.filename}
              </Link>
              <span className="text-xs text-muted-foreground">
                {[d.invoice_number && `No. ${d.invoice_number}`, d.invoice_date, d.total != null && `${d.total.toFixed(2)} ${d.currency ?? ""}`.trim()]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
              <Button
                variant="ghost"
                size="xs"
                className="ml-auto"
                disabled={busy === d.job_id || locked}
                onClick={() => dismiss(d.job_id, !d.dismissed)}
              >
                {d.dismissed ? "Undo: not a duplicate" : "Not a duplicate"}
              </Button>
            </div>
            <p className="text-xs text-muted-foreground">{d.reason}</p>
          </li>
        ))}
      </ul>
    </div>
  )
}
