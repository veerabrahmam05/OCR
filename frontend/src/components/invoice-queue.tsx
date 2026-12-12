"use client"

import Link from "next/link"
import { DownloadIcon, Loader2Icon } from "lucide-react"
import { useEffect, useState } from "react"

import { EmailIntake } from "@/components/email-intake"
import { REVIEW_STATUS } from "@/components/invoice-review"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { usePolling } from "@/hooks/use-polling"
import { api } from "@/lib/api"
import type { InvoiceSort, ReviewStatus } from "@/lib/types"
import { cn } from "@/lib/utils"

type Tab = ReviewStatus | "all"

const TABS: { value: Tab; label: string }[] = [
  { value: "needs_review", label: "Needs review" },
  { value: "approved", label: "Approved" },
  { value: "exported", label: "Exported" },
  { value: "rejected", label: "Rejected" },
  { value: "all", label: "All" },
]

const SORTS: Record<InvoiceSort, string> = {
  recent: "Newest first",
  due: "Due soonest",
  date: "Invoice date",
  total: "Largest total",
  vendor: "Vendor A–Z",
}

/** The review queue: finished invoices by status, with search and sorting. */
export function InvoiceQueue() {
  const [tab, setTab] = useState<Tab>("needs_review")
  const [search, setSearch] = useState("")
  const [q, setQ] = useState("")
  const [sort, setSort] = useState<InvoiceSort>("due")

  // Search as the user types, but ask the server only once they pause.
  useEffect(() => {
    const timer = setTimeout(() => setQ(search), 250)
    return () => clearTimeout(timer)
  }, [search])

  const { data, error, refresh } = usePolling(
    () => api.invoices({ status: tab === "all" ? undefined : tab, q, sort }),
    5000,
    undefined,
    [tab, q, sort],
  )
  // Read the clock only once data has loaded: during the prerender there is none, and the current
  // time must not be baked into it.
  const { data: exports, refresh: refreshExports } = usePolling(() => api.exports(), 10000)
  const [exporting, setExporting] = useState(false)
  const [exportError, setExportError] = useState<string | null>(null)

  async function exportApproved() {
    setExporting(true)
    setExportError(null)
    try {
      const made = await api.createExport()
      window.location.href = api.exportUrl(made.id, "csv") // starts the download
      refreshExports()
    } catch (e) {
      setExportError(e instanceof Error ? e.message : "Export failed")
    } finally {
      setExporting(false)
    }
  }
  const today = data ? new Date().toISOString().slice(0, 10) : ""
  const total = data ? data.counts.needs_review + data.counts.approved + data.counts.rejected + data.counts.exported : 0

  return (
    <Card>
      <CardHeader>
        <CardTitle>Invoices</CardTitle>
        <CardDescription>
          Every finished invoice job. Open one to check its values, then approve or reject it.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <EmailIntake onImported={refresh} />
        <div className="flex flex-wrap items-center gap-3">
          <Tabs value={tab} onValueChange={(v) => setTab(v as Tab)}>
            <TabsList>
              {TABS.map((t) => (
                <TabsTrigger key={t.value} value={t.value}>
                  {t.label}
                  {data && (
                    <span className="ml-1.5 text-xs text-muted-foreground tabular-nums">
                      {t.value === "all" ? total : data.counts[t.value]}
                    </span>
                  )}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
          <Input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search vendor, invoice number or file"
            aria-label="Search invoices"
            className="w-72"
          />
          <Select value={sort} onValueChange={(v) => v && setSort(v as InvoiceSort)} items={SORTS}>
            <SelectTrigger className="w-44" aria-label="Sort by">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {Object.entries(SORTS).map(([value, label]) => (
                <SelectItem key={value} value={value}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {tab === "approved" && data && (
          <div className="flex items-center gap-3">
            <Button size="sm" disabled={exporting || data.counts.approved === 0} onClick={exportApproved}>
              {exporting ? <Loader2Icon className="animate-spin" /> : <DownloadIcon />}
              Export {data.counts.approved} approved (CSV)
            </Button>
            <span className="text-xs text-muted-foreground">
              Downloads invoices.csv and lines.csv, then marks these invoices exported and locked.
            </span>
          </div>
        )}
        {exportError && <p className="text-sm text-destructive">{exportError}</p>}
        {error && <p className="text-sm text-destructive">{error.message}</p>}
        {!error && data?.items.length === 0 && (
          <p className="text-sm text-muted-foreground">
            {q.trim()
              ? "No invoices match your search."
              : total === 0
                ? "No invoices yet. Upload a PDF with the Invoice schema to start."
                : "Nothing here."}
          </p>
        )}
        {data && data.items.length > 0 && (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Vendor</TableHead>
                <TableHead>Invoice no.</TableHead>
                <TableHead>Invoice date</TableHead>
                <TableHead>Due</TableHead>
                <TableHead className="text-right">Total</TableHead>
                <TableHead>Checks</TableHead>
                {tab === "all" && <TableHead>Status</TableHead>}
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.items.map((i) => (
                <TableRow key={i.job_id}>
                  <TableCell className="max-w-56 truncate font-medium">
                    <Link href={`/jobs/${i.job_id}`} className="hover:underline" title={i.filename}>
                      {i.vendor_name ?? <span className="text-muted-foreground">{i.filename}</span>}
                    </Link>
                  </TableCell>
                  <TableCell>{i.invoice_number ?? "–"}</TableCell>
                  <TableCell className="text-muted-foreground">{i.invoice_date ?? "–"}</TableCell>
                  <TableCell
                    className={cn(
                      "text-muted-foreground",
                      i.status === "needs_review" && i.due_date && i.due_date < today && "text-destructive",
                    )}
                    title={i.status === "needs_review" && i.due_date && i.due_date < today ? "Past its due date" : undefined}
                  >
                    {i.due_date ?? "–"}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {i.total != null ? `${i.total.toFixed(2)} ${i.currency ?? ""}`.trim() : "–"}
                  </TableCell>
                  <TableCell>
                    <div className="flex gap-1">
                      {i.check_errors > 0 && (
                        <Badge variant="outline" className="border-destructive text-destructive">
                          {i.check_errors} failed
                        </Badge>
                      )}
                      {i.check_warnings > 0 && (
                        <Badge variant="outline" className="border-amber-500 text-amber-600">
                          {i.check_warnings} warning{i.check_warnings > 1 ? "s" : ""}
                        </Badge>
                      )}
                      {i.check_errors + i.check_warnings === 0 && <span className="text-muted-foreground">–</span>}
                    </div>
                  </TableCell>
                  {tab === "all" && (
                    <TableCell>
                      <Badge variant="outline" className={REVIEW_STATUS[i.status].className}>
                        {REVIEW_STATUS[i.status].label}
                      </Badge>
                    </TableCell>
                  )}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
        {tab === "exported" && exports && exports.length > 0 && (
          <div className="flex flex-col gap-1 border-t pt-3">
            <p className="text-xs font-medium text-muted-foreground">Past exports</p>
            {exports.map((x) => (
              <div key={x.id} className="flex items-center gap-3 text-sm">
                <span>
                  #{x.id} · {new Date(x.created_at).toLocaleString()} · {x.count} invoice{x.count === 1 ? "" : "s"}
                </span>
                <a className="text-xs underline" href={api.exportUrl(x.id, "csv")}>CSV (zip)</a>
                <a className="text-xs underline" href={api.exportUrl(x.id, "json")}>JSON</a>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
