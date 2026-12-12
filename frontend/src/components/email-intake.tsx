"use client"

import { Loader2Icon, MailIcon } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { usePolling } from "@/hooks/use-polling"
import { api } from "@/lib/api"
import type { EmailMessage } from "@/lib/types"

const OUTCOME: Record<EmailMessage["outcome"], string> = {
  imported: "imported",
  partly_imported: "partly imported",
  no_pdf: "no PDF attached",
  sender_not_allowed: "sender not allowed",
  too_large: "too large",
  duplicate_file: "already imported",
}

/** Whether invoices are arriving by email, when the mailbox was last checked, and what happened to recent mail. */
export function EmailIntake({ onImported }: { onImported?: () => void }) {
  const { data, setData } = usePolling(() => api.emailStatus(), 15000)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [open, setOpen] = useState(false)

  if (!data?.enabled) return null

  async function checkNow() {
    setBusy(true)
    setError(null)
    try {
      setData(await api.pollEmail())
      onImported?.()
    } catch (e) {
      setError(e instanceof Error ? e.message : "Check failed")
    } finally {
      setBusy(false)
    }
  }

  const checked = data.last_poll_at ? new Date(data.last_poll_at).toLocaleTimeString() : "not yet"
  return (
    <div className="flex flex-col gap-2 rounded-md border px-3 py-2 text-sm">
      <div className="flex flex-wrap items-center gap-3">
        <MailIcon className="size-4 text-muted-foreground" />
        <span>
          Mailbox checked {checked}
          {data.last_imported > 0 && ` · ${data.last_imported} new invoice${data.last_imported > 1 ? "s" : ""}`}
        </span>
        <Button variant="outline" size="xs" disabled={busy} onClick={checkNow}>
          {busy && <Loader2Icon className="animate-spin" />} Check now
        </Button>
        {data.recent.length > 0 && (
          <button className="text-xs underline" onClick={() => setOpen(!open)}>
            {open ? "Hide" : "Show"} recent mail
          </button>
        )}
      </div>
      {(data.last_error || error) && <p className="text-xs text-destructive">{data.last_error ?? error}</p>}
      {open && (
        <ul className="flex flex-col gap-1 text-xs text-muted-foreground">
          {data.recent.map((m, i) => (
            <li key={i}>
              {new Date(m.handled_at).toLocaleString()} · {m.sender ?? "unknown sender"} · {m.subject ?? "(no subject)"} ·{" "}
              <span className="text-foreground">{OUTCOME[m.outcome]}</span>
              {m.job_ids.length > 0 && ` (${m.job_ids.length})`}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
