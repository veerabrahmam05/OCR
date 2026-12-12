"use client"

import Link from "next/link"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { usePolling } from "@/hooks/use-polling"
import { api } from "@/lib/api"

export function VendorList() {
  const { data: vendors, error } = usePolling(api.vendors, 5000)
  return (
    <Card>
      <CardHeader>
        <CardTitle>Vendors</CardTitle>
        <CardDescription>
          Found from the invoices: by tax ID, or by a similar name. Open an invoice to confirm or change its vendor.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {error && <p className="text-sm text-destructive">{error.message}</p>}
        {!error && vendors?.length === 0 && (
          <p className="text-sm text-muted-foreground">No vendors yet. They appear when an invoice is extracted.</p>
        )}
        {vendors && vendors.length > 0 && (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Name</TableHead>
                <TableHead>Tax ID</TableHead>
                <TableHead className="text-right">Invoices</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {vendors.map((v) => (
                <TableRow key={v.id}>
                  <TableCell className="max-w-72 truncate font-medium">
                    <Link href={`/vendors/${v.id}`} className="hover:underline">
                      {v.name}
                    </Link>
                  </TableCell>
                  <TableCell className="font-mono text-xs text-muted-foreground">{v.tax_id ?? "–"}</TableCell>
                  <TableCell className="text-right tabular-nums">{v.invoice_count}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  )
}
