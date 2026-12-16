import type {
  CorrectionValue,
  EmailStatus,
  ExportSummary,
  InvoiceList,
  InvoiceSort,
  JobDetail,
  JobOptions,
  JobSummary,
  ReviewStatus,
  SettingsView,
  VendorDetail,
  VendorSummary,
} from "@/lib/types"

// Inlined at build time (NEXT_PUBLIC_*). Set it in frontend/.env.local.
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "")

type ErrorDetail = string | { loc?: (string | number)[]; msg: string }[] | undefined

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    /** The raw `detail` of a FastAPI error, e.g. per-field validation errors. */
    public detail?: ErrorDetail,
  ) {
    super(message)
  }

  /** Field path -> message, for errors whose `loc` names a field. */
  fieldErrors(): Map<string, string> {
    const out = new Map<string, string>()
    if (Array.isArray(this.detail)) {
      for (const d of this.detail) {
        const field = d.loc?.[0]
        if (typeof field === "string") out.set(field, d.msg)
      }
    }
    return out
  }
}

function formatDetail(detail: ErrorDetail): string | undefined {
  if (typeof detail === "string") return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        const field = (d.loc ?? []).filter((p) => typeof p === "string").join(".")
        return field ? `${field}: ${d.msg}` : d.msg
      })
      .join("; ")
  }
  return undefined
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init })
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is the backend running?`)
  }
  if (!response.ok) {
    let detail: ErrorDetail
    try {
      detail = (await response.json()).detail
    } catch {
      // non-JSON error body
    }
    throw new ApiError(response.status, formatDetail(detail) ?? response.statusText, detail)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

const post = <T>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })

export const api = {
  settings: () => request<SettingsView>("/settings"),
  jobs: () => request<JobSummary[]>("/jobs"),
  job: (id: string) => request<JobDetail>(`/jobs/${id}`),
  /** Process a failed job again from its stored PDF, with the current server settings. */
  rerun: (id: string) => post<JobDetail>(`/jobs/${id}/rerun`, {}),
  deleteJob: (id: string) => request<void>(`/jobs/${id}`, { method: "DELETE" }),
  createJob: (file: File, options: JobOptions) => {
    const body = new FormData()
    body.append("file", file)
    body.append("options", JSON.stringify(options))
    return request<JobSummary>("/jobs", { method: "POST", body })
  },
  /** Save corrections together: all are applied, or none (422 with per-field errors). */
  saveCorrections: (id: string, changes: { field: string; value: CorrectionValue }[]) =>
    request<JobDetail>(`/jobs/${id}/corrections`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ changes }),
    }),
  revertCorrection: (id: string, field: string) =>
    request<JobDetail>(`/jobs/${id}/corrections?field=${encodeURIComponent(field)}`, { method: "DELETE" }),
  vendors: () => request<VendorSummary[]>("/vendors"),
  vendor: (id: number) => request<VendorDetail>(`/vendors/${id}`),
  /** Confirm or change an invoice's vendor: an existing one by id, or a new one by name. */
  setVendor: (jobId: string, choice: { vendor_id: number } | { name: string }) =>
    request<JobDetail>(`/jobs/${jobId}/vendor`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(choice),
    }),
  /** Say that another invoice is not a duplicate of this one (or take that back). */
  setDuplicateDismissed: (jobId: string, otherId: string, dismissed: boolean) =>
    request<JobDetail>(`/jobs/${jobId}/duplicates/${otherId}/dismissal`, { method: dismissed ? "PUT" : "DELETE" }),
  /** Approve an invoice (locks it). With blockers present, `overrideNote` says why to approve anyway. */
  approve: (id: string, overrideNote?: string) => post<JobDetail>(`/jobs/${id}/approve`, overrideNote ? { override_note: overrideNote } : {}),
  reject: (id: string, reason: string) => post<JobDetail>(`/jobs/${id}/reject`, { reason }),
  reopen: (id: string) => post<JobDetail>(`/jobs/${id}/reopen`, {}),
  /** Export the approved invoices (all not yet exported, or `jobIds`). They become "exported" and stay locked. */
  createExport: (jobIds?: string[]) => post<ExportSummary>("/exports", jobIds ? { job_ids: jobIds } : {}),
  emailStatus: () => request<EmailStatus>("/email"),
  pollEmail: () => post<EmailStatus>("/email/poll", {}),
  exports: () => request<ExportSummary[]>("/exports"),
  exportUrl: (id: number, format: "csv" | "json") => `${API_URL}/exports/${id}/download?format=${format}`,
  invoices: (params: { status?: ReviewStatus; q?: string; sort?: InvoiceSort }) => {
    const query = new URLSearchParams()
    if (params.status) query.set("status", params.status)
    if (params.q?.trim()) query.set("q", params.q.trim())
    if (params.sort) query.set("sort", params.sort)
    return request<InvoiceList>(`/invoices?${query}`)
  },
  pageImageUrl: (id: string, page: number, dpi: number) =>
    `${API_URL}/jobs/${id}/pages/${page}/image?dpi=${dpi}`,
}
