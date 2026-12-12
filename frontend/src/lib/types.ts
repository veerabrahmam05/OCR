// Mirrors the FastAPI response models in backend/src/ocr_pipeline/{api,models}.

export type BBox = [number, number, number, number] // x0, y0, x1, y1 in PDF points

export type JobStatus =
  | "queued"
  | "classifying"
  | "extracting_text"
  | "extracting_data"
  | "linking"
  | "done"
  | "failed"

export type PageType = "digital" | "scanned" | "empty"
export type ExtractionMethod = "text_layer" | "ocr" | "none"
export type SourceStatus = "verified" | "fuzzy" | "wrong_page" | "not_found" | "unknown_field"
export type Provider = "anthropic" | "openai" | "ollama"

export interface PageClassification {
  page_number: number
  page_type: PageType
  needs_ocr: boolean
  reason: string
  quality_score: number | null
  threshold: number
  score_components: Record<string, number>
}

export interface ContentBlock {
  kind: string
  bbox: BBox
  start: number
  end: number
  text: string
}

export interface PageContent {
  page_number: number
  width: number
  height: number
  method: ExtractionMethod
  ocr_engine: string | null
  markdown: string
  blocks: ContentBlock[]
  classification: PageClassification
}

export interface ExtractedDocument {
  source: string
  page_count: number
  pages: PageContent[]
}

export interface SourceVerification {
  status: SourceStatus
  score: number
  page: number | null
  matched_text: string | null
  boxes: BBox[]
  value: unknown
  value_found: boolean | null
}

export interface SourceRef {
  field: string
  page: number
  quote: string
  verification: SourceVerification | null
}

export interface FieldConflict {
  field: string
  values: unknown[]
  pages: number[][]
}

export interface ExtractionResult {
  data: Record<string, unknown>
  sources: SourceRef[]
  unsourced_fields: string[]
  conflicts: FieldConflict[]
  warnings: string[]
  provider: string
  model: string
  chunks: number
  input_tokens: number
  output_tokens: number
}

export interface JobOptions {
  schema_name?: string | null
  json_schema?: Record<string, unknown> | null
  instructions?: string | null
  extract_data?: boolean
  provider?: Provider | null
  model?: string | null
  effort?: string | null
  quality_threshold?: number | null
  table_format?: "markdown" | "html" | null
  date_order?: DateOrder | null
  page_images?: PageImages | null
}

/** Which pages are also sent to the LLM as images. */
export type PageImages = "off" | "scanned" | "all"

export type DateOrder = "auto" | "DMY" | "MDY" | "YMD"

export interface JobSummary {
  id: string
  filename: string
  status: JobStatus
  error: string | null
  created_at: string
  updated_at: string
  page_count: number | null
}

export interface Correction {
  field: string
  value: unknown
  original_value: unknown
  corrected_at: string
}

export interface JobDetail extends JobSummary {
  options: JobOptions
  document: ExtractedDocument | null
  /** `result.data` has the user's corrections applied; `original_data` is the LLM's output. */
  result: ExtractionResult | null
  original_data: Record<string, unknown> | null
  corrections: Correction[]
  /** Schema fields still without a value, which the user may fill in. */
  empty_fields: EmptyField[]
  /** Consistency checks on the corrected data; null unless the job used the invoice schema. */
  invoice_checks: InvoiceCheck[] | null
  /** Who the invoice is from, and invoices that look like it; null unless an invoice job with data. */
  vendor: VendorLink | null
  duplicates: Duplicate[] | null
  /** Approval state and history; null unless an invoice job with data. */
  review: Review | null
}

export type ReviewStatus = "needs_review" | "approved" | "rejected" | "exported"

export interface EmailMessage {
  sender: string | null
  subject: string | null
  outcome: "imported" | "partly_imported" | "no_pdf" | "sender_not_allowed" | "too_large" | "duplicate_file"
  job_ids: string[]
  handled_at: string
}

export interface EmailStatus {
  enabled: boolean
  last_poll_at: string | null
  last_error: string | null
  last_imported: number
  recent: EmailMessage[]
}

export interface ExportSummary {
  id: number
  created_at: string
  count: number
}

export interface Blocker {
  kind: "check" | "duplicate"
  message: string
  /** Fields to look at, for a check. */
  fields: string[]
}

export interface InvoiceEvent {
  kind: string
  detail: Record<string, unknown>
  created_at: string
}

export interface Review {
  status: ReviewStatus
  /** The reason for a rejection, or why approval went ahead despite blockers. */
  note: string | null
  decided_at: string | null
  /** What stops the invoice being approved without an override note (only while it waits for review). */
  blockers: Blocker[]
  /** Oldest first. */
  events: InvoiceEvent[]
}

export interface InvoiceRow {
  job_id: string
  filename: string
  status: ReviewStatus
  vendor_id: number | null
  vendor_name: string | null
  invoice_number: string | null
  invoice_date: string | null
  due_date: string | null
  total: number | null
  currency: string | null
  /** Failed checks that block approval. */
  check_errors: number
  check_warnings: number
  created_at: string
}

export type InvoiceSort = "recent" | "due" | "date" | "total" | "vendor"

export interface InvoiceList {
  items: InvoiceRow[]
  /** Invoices per status, whatever the filters. */
  counts: Record<ReviewStatus, number>
}

export interface VendorRef {
  id: number
  name: string
  tax_id: string | null
}

export interface VendorLink {
  vendor: VendorRef | null
  /** True once a reviewer chose or confirmed the vendor; until then it is the app's guess. */
  confirmed: boolean
  /** A similar vendor that was not matched automatically. */
  suggestion: VendorRef | null
}

export type DuplicateLevel = "exact" | "likely" | "possible"

export interface Duplicate {
  job_id: string
  filename: string
  level: DuplicateLevel
  reason: string
  /** A reviewer said these are not duplicates. */
  dismissed: boolean
  invoice_number: string | null
  invoice_date: string | null
  total: number | null
  currency: string | null
}

export interface VendorSummary extends VendorRef {
  invoice_count: number
}

export interface VendorInvoice {
  job_id: string
  filename: string
  invoice_number: string | null
  invoice_date: string | null
  total: number | null
  currency: string | null
}

export interface VendorDetail extends VendorRef {
  invoices: VendorInvoice[]
}

export interface CheckProblem {
  message: string
  /** JSON paths of the fields involved, e.g. "line_items[0].amount". */
  fields: string[]
}

export interface InvoiceCheck {
  code: string
  label: string
  severity: "error" | "warning"
  status: "passed" | "failed" | "skipped"
  /** Why the check was skipped. */
  note: string | null
  problems: CheckProblem[]
}

export interface EmptyField {
  field: string
  type: "string" | "number" | "integer" | "boolean"
  format: string | null
}

export type CorrectionValue = string | number | boolean | null

export interface ProviderInfo {
  name: Provider
  default_model: string
  configured: boolean
}

export interface SettingsView {
  providers: ProviderInfo[]
  default_provider: Provider
  efforts: string[]
  default_effort: string
  quality_threshold: number
  table_formats: ("markdown" | "html")[]
  default_table_format: "markdown" | "html"
  schemas: string[]
  date_orders: DateOrder[]
  default_date_order: DateOrder
  page_image_modes: PageImages[]
  default_page_images: PageImages
  max_upload_mb: number
  page_image_max_dpi: number
}

export const FINISHED: JobStatus[] = ["done", "failed"]
export const TEXT_READY: JobStatus[] = ["extracting_data", "linking", "done"]
