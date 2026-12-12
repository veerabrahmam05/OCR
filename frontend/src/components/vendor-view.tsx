"use client"

import Link from "next/link"
import { use } from "react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { usePolling } from "@/hooks/use-polling"
import { ApiError, api } from "@/lib/api"

export function VendorView({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params)
  const { data: vendor, error } = usePolling(() => api.vendor(Number(id)), 5000, undefined, [id])

  if (error && !vendor) {
    const gone = error instanceof ApiError && error.status === 404
    return (
      <Alert variant="destructive">
        <AlertTitle>{gone ? "Vendor not found" : "Could not load the vendor"}</AlertTitle>
        <AlertDescription>
          {gone ? "It may have been removed with its last invoice." : error.message}{" "}
          <Link href="/vendors" className="underline">
            All vendors
          </Link>
        </AlertDescription>
      </Alert>
    )
  }
  if (!vendor) return <Skeleton className="h-64 w-full rounded-xl" />

  return (
    <Card>
      <CardHeader>
        <CardTitle>{vendor.name}</CardTitle>
        <CardDescription>
          {vendor.tax_id ? `Tax ID ${vendor.tax_id} · ` : ""}
          {vendor.invoices.length} invoice{vendor.invoices.length === 1 ? "" : "s"} ·{" "}
          <Link href="/vendors" className="underline">
            All vendors
          </Link>
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>File</TableHead>
              <TableHead>Invoice no.</TableHead>
              <TableHead>Date</TableHead>
              <TableHead className="text-right">Total</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {vendor.invoices.map((i) => (
              <TableRow key={i.job_id}>
                <TableCell className="max-w-56 truncate font-medium">
                  <Link href={`/jobs/${i.job_id}`} className="hover:underline">
                    {i.filename}
                  </Link>
                </TableCell>
                <TableCell>{i.invoice_number ?? "–"}</TableCell>
                <TableCell className="text-muted-foreground">{i.invoice_date ?? "–"}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {i.total != null ? `${i.total.toFixed(2)} ${i.currency ?? ""}`.trim() : "–"}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  )
}
