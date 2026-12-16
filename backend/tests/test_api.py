"""HTTP API tests with a fake LLM provider (real classification/OCR, no network)."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from llm_fakes import FakeProvider
from pdf_builders import add_digital, add_scanned, draw_invoice

from ocr_pipeline.api.app import create_app
from ocr_pipeline.config import StorageSettings, load_settings
from ocr_pipeline.extract import create_engine
from ocr_pipeline.llm.providers.base import LLMRefusal

REPO_CONFIG = Path(__file__).parents[1] / "config" / "default.toml"

INVOICE_REPLY = {
    "data": {"invoice_number": "INV-2026-0042", "total": 410.0, "line_items": []},
    "sources": [
        {"field": "invoice_number", "page": 1, "quote": "Invoice INV-2026-0042"},
        {"field": "total", "page": 1, "quote": "Total due: 410.00 USD"},
    ],
}


@pytest.fixture(scope="module")
def base_settings():
    s = load_settings(REPO_CONFIG)
    try:
        engine = create_engine(s.ocr)
    except FileNotFoundError as e:
        pytest.skip(f"Tesseract not available: {e}")
    return s, engine


class Factory:
    """Provider factory that records the LLM settings each job was given."""

    def __init__(self):
        self.replies: list = []
        self.seen = []
        self.providers: list[FakeProvider] = []

    def __call__(self, llm):
        self.seen.append(llm)
        provider = FakeProvider(self.replies)  # shares the queue: one reply per LLM call
        self.providers.append(provider)
        return provider

    def prompts(self) -> list[str]:
        return [c["user"] for p in self.providers for c in p.calls]


def with_data_dir(settings, path):
    return settings.model_copy(update={"storage": StorageSettings(data_dir=path)})


@pytest.fixture
def api(base_settings, tmp_path):
    settings, engine = base_settings
    factory = Factory()
    with TestClient(create_app(with_data_dir(settings, tmp_path), factory, engine)) as client:
        yield client, factory


@pytest.fixture(scope="module")
def invoice_pdf() -> bytes:
    with pymupdf.open() as d:
        draw_invoice(d.new_page())
        add_digital(d)
        return d.tobytes()


def submit(client, pdf: bytes, filename="invoice.pdf", **options):
    return client.post(
        "/jobs",
        files={"file": (filename, pdf, "application/pdf")},
        data={"options": json.dumps(options)},
    )


def wait(client, job_id: str, timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.1)
    raise TimeoutError(f"job {job_id} still {job['status']}")


# --- metadata ------------------------------------------------------------------------


def test_health(api):
    assert api[0].get("/health").json() == {"status": "ok"}


def test_settings_for_the_ui(api):
    s = api[0].get("/settings").json()
    assert s["default_provider"] == "anthropic"
    assert [p["name"] for p in s["providers"]] == ["anthropic", "openai", "ollama"]
    assert all(p["configured"] == bool(p["default_model"]) for p in s["providers"])
    assert "medium" in s["efforts"] and s["table_formats"] == ["markdown", "html"]
    assert s["schemas"] == ["invoice", "contract"]
    assert 0 < s["quality_threshold"] < 1
    assert s["date_orders"] == ["auto", "DMY", "MDY", "YMD"]
    assert s["default_date_order"] in s["date_orders"]


def test_date_order_option_reaches_the_prompt(api, invoice_pdf):
    client, factory = api
    factory.replies.append(INVOICE_REPLY)
    job = wait(client, submit(client, invoice_pdf, schema_name="invoice", date_order="MDY").json()["id"])
    assert job["status"] == "done", job["error"]
    assert "month first (MM/DD/YYYY)" in factory.prompts()[-1]


def test_schemas(api):
    schemas = {s["name"]: s["json_schema"] for s in api[0].get("/schemas").json()}
    assert "invoice_number" in schemas["invoice"]["properties"]


# --- full job ----------------------------------------------------------------------


def test_invoice_job_end_to_end(api, invoice_pdf):
    client, factory = api
    factory.replies.append(INVOICE_REPLY)
    r = submit(client, invoice_pdf, schema_name="invoice", instructions="Amounts in USD.")
    assert r.status_code == 202
    created = r.json()
    # The worker may already be at any stage by the time we get the response.
    assert created["status"] != "failed" and created["filename"] == "invoice.pdf"

    job = wait(client, created["id"])
    assert job["status"] == "done", job["error"]
    assert job["page_count"] == 2
    assert job["document"]["source"] == "invoice.pdf"
    assert all(p["words"] == [] for p in job["document"]["pages"])  # trimmed by default

    result = job["result"]
    assert result["data"]["invoice_number"] == "INV-2026-0042"
    statuses = {s["field"]: s["verification"]["status"] for s in result["sources"]}
    assert statuses == {"invoice_number": "verified", "total": "verified"}
    assert result["sources"][0]["verification"]["boxes"]

    with_words = client.get(f"/jobs/{created['id']}", params={"include_words": True}).json()
    assert with_words["document"]["pages"][0]["words"]


def test_text_only_job_makes_no_llm_call(api, invoice_pdf):
    client, factory = api
    job = wait(client, submit(client, invoice_pdf, extract_data=False).json()["id"])
    assert job["status"] == "done" and job["result"] is None
    assert "INV-2026-0042" in job["document"]["pages"][0]["markdown"]
    assert factory.seen == []


def test_overrides_reach_the_pipeline(api, invoice_pdf):
    client, factory = api
    factory.replies.append(INVOICE_REPLY)
    r = submit(
        client, invoice_pdf, schema_name="invoice", provider="openai", model="gpt-test",
        quality_threshold=0.42, table_format="html",
    )  # fmt: skip
    job = wait(client, r.json()["id"])
    assert job["status"] == "done", job["error"]
    assert factory.seen[-1].provider == "openai" and factory.seen[-1].openai.model == "gpt-test"
    assert job["document"]["pages"][0]["classification"]["threshold"] == 0.42
    assert "<table>" in job["document"]["pages"][0]["markdown"]


def test_llm_failure_marks_job_failed(api, invoice_pdf):
    client, factory = api
    factory.replies.append(LLMRefusal("declined (category: cyber)"))
    job = wait(client, submit(client, invoice_pdf, instructions="all values").json()["id"])
    assert job["status"] == "failed"
    assert "declined" in job["error"]
    assert job["document"] is not None  # text extraction still available


# --- page images ----------------------------------------------------------------------


def test_page_image(api, invoice_pdf):
    client, _ = api
    job = wait(client, submit(client, invoice_pdf, extract_data=False).json()["id"])
    r = client.get(f"/jobs/{job['id']}/pages/1/image", params={"dpi": 72})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    pix = pymupdf.Pixmap(r.content)
    assert (pix.width, pix.height) == (595, 842)  # A4 at 72 dpi = PDF points

    capped = pymupdf.Pixmap(client.get(f"/jobs/{job['id']}/pages/1/image", params={"dpi": 5000}).content)
    assert capped.width == round(595 * 200 / 72)  # page_image_max_dpi
    assert client.get(f"/jobs/{job['id']}/pages/3/image").status_code == 404


# --- validation -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {},  # nothing to extract
        {"schema_name": "invoice", "json_schema": {"type": "object"}},
        {"schema_name": "receipt"},
        {"instructions": "x", "unexpected": 1},
        {"instructions": "x", "quality_threshold": 2},
        {"json_schema": {"type": "array"}},
    ],
)
def test_invalid_options_rejected(api, invoice_pdf, options):
    assert submit(api[0], invoice_pdf, **options).status_code == 422


def test_options_must_be_json(api, invoice_pdf):
    r = api[0].post(
        "/jobs", files={"file": ("a.pdf", invoice_pdf, "application/pdf")}, data={"options": "{bad"}
    )
    assert r.status_code == 422


def test_non_pdf_rejected(api):
    assert submit(api[0], b"hello world", "notes.pdf", extract_data=False).status_code == 415


def test_too_large_rejected(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    small = with_data_dir(settings, tmp_path)
    small = small.model_copy(update={"api": small.api.model_copy(update={"max_upload_mb": 0.001})})
    with TestClient(create_app(small, Factory(), engine)) as client:
        assert submit(client, invoice_pdf, extract_data=False).status_code == 413


def test_unusable_provider_rejected_up_front(api, invoice_pdf):
    client, factory = api

    def broken(llm):
        raise ValueError("no Ollama model configured")

    client.app.state.manager.provider_factory = broken
    r = submit(client, invoice_pdf, instructions="x", provider="ollama")
    assert r.status_code == 400 and "not usable" in r.json()["detail"]


# --- job list / delete / eviction -----------------------------------------------------------


def test_list_and_delete(api, invoice_pdf):
    client, _ = api
    job_id = wait(client, submit(client, invoice_pdf, extract_data=False).json()["id"])["id"]
    assert job_id in [j["id"] for j in client.get("/jobs").json()]
    assert client.delete(f"/jobs/{job_id}").status_code == 204
    assert client.get(f"/jobs/{job_id}").status_code == 404
    assert client.delete(f"/jobs/{job_id}").status_code == 404
    assert not (client.app.state.manager.store.jobs_dir / job_id).exists()  # files removed too


# --- persistence --------------------------------------------------------------------------


def done_invoice_job(client, factory, pdf, reply=INVOICE_REPLY, **options) -> str:
    factory.replies.append(reply)
    job = wait(client, submit(client, pdf, **({"schema_name": "invoice"} | options)).json()["id"])
    assert job["status"] == "done", job["error"]
    return job["id"]


def test_jobs_survive_a_restart(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    settings = with_data_dir(settings, tmp_path)
    factory = Factory()
    with TestClient(create_app(settings, factory, engine)) as client:
        job_id = done_invoice_job(client, factory, invoice_pdf)
        before = client.get(f"/jobs/{job_id}").json()

    with TestClient(create_app(settings, Factory(), engine)) as client:
        assert [j["id"] for j in client.get("/jobs").json()] == [job_id]
        after = client.get(f"/jobs/{job_id}").json()
        assert after == before
        assert client.get(f"/jobs/{job_id}/pages/1/image").status_code == 200


def test_interrupted_job_runs_again_after_restart(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    settings = with_data_dir(settings, tmp_path)
    with TestClient(create_app(settings, Factory(), engine)) as client:
        job_id = wait(client, submit(client, invoice_pdf, extract_data=False).json()["id"])["id"]
        manager = client.app.state.manager
        job = manager.get(job_id)
        # Simulate a server that stopped mid-OCR.
        manager.store.save_job(dataclasses.replace(job.row(), status="extracting_text"))
        (manager.store.jobs_dir / job_id / "document.json").unlink()

    with TestClient(create_app(settings, Factory(), engine)) as client:
        job = wait(client, job_id)
        assert job["status"] == "done" and job["error"] is None
        assert "INV-2026-0042" in job["document"]["pages"][0]["markdown"]


# --- corrections --------------------------------------------------------------------------


def save(client, job_id, changes: dict):
    body = {"changes": [{"field": f, "value": v} for f, v in changes.items()]}
    return client.put(f"/jobs/{job_id}/corrections", json=body)


def correct(client, job_id, field, value):
    return save(client, job_id, {field: value})


def test_correction_is_applied_and_original_kept(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)

    r = correct(client, job_id, "invoice_number", "INV-2026-0043")
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["result"]["data"]["invoice_number"] == "INV-2026-0043"
    assert job["original_data"]["invoice_number"] == "INV-2026-0042"
    [c] = job["corrections"]
    assert c["field"] == "invoice_number" and c["value"] == "INV-2026-0043"
    assert c["original_value"] == "INV-2026-0042"
    assert client.get(f"/jobs/{job_id}").json()["result"]["data"]["invoice_number"] == "INV-2026-0043"


def test_correction_value_is_coerced_by_the_schema(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    job = correct(client, job_id, "total", "415.5").json()
    assert job["result"]["data"]["total"] == 415.5
    assert job["corrections"][0]["value"] == 415.5


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("total", "four hundred", "total"),  # fails the schema
        ("invoice_date", "next tuesday", "invoice_date"),
        ("no_such_field", "x", "no such field"),
        ("line_items", "x", "not a single value"),
    ],
)
def test_invalid_corrections_rejected(api, invoice_pdf, field, value, message):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    r = correct(client, job_id, field, value)
    assert r.status_code == 422 and message in r.text
    assert client.get(f"/jobs/{job_id}").json()["corrections"] == []


def test_revert_restores_the_extracted_value(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    correct(client, job_id, "total", 999)
    correct(client, job_id, "total", 998)  # second change replaces the first

    job = client.get(f"/jobs/{job_id}").json()
    assert [(c["value"], c["original_value"]) for c in job["corrections"]] == [(998, 410.0)]

    r = client.delete(f"/jobs/{job_id}/corrections", params={"field": "total"})
    assert r.status_code == 200
    assert r.json()["result"]["data"]["total"] == 410.0 and r.json()["corrections"] == []
    assert client.delete(f"/jobs/{job_id}/corrections", params={"field": "total"}).status_code == 404
    # Every change is kept in the log.
    assert client.app.state.manager.store.correction_count(job_id) == 3


def test_correcting_back_to_the_extracted_value_clears_the_correction(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    correct(client, job_id, "total", 1.0)
    assert correct(client, job_id, "total", 410).json()["corrections"] == []


def test_corrections_survive_a_restart(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    settings = with_data_dir(settings, tmp_path)
    factory = Factory()
    with TestClient(create_app(settings, factory, engine)) as client:
        job_id = done_invoice_job(client, factory, invoice_pdf)
        correct(client, job_id, "invoice_number", "INV-2026-0043")
    with TestClient(create_app(settings, Factory(), engine)) as client:
        job = client.get(f"/jobs/{job_id}").json()
        assert job["result"]["data"]["invoice_number"] == "INV-2026-0043"
        assert job["original_data"]["invoice_number"] == "INV-2026-0042"


def test_free_form_correction(api, invoice_pdf):
    client, factory = api
    reply = {
        "data": {"fields": [{"name": "invoice_number", "value": "INV-2026-0042"}]},
        "sources": [{"field": "invoice_number", "page": 1, "quote": "Invoice INV-2026-0042"}],
    }
    factory.replies.append(reply)
    job_id = wait(client, submit(client, invoice_pdf, instructions="the invoice number").json()["id"])["id"]
    job = correct(client, job_id, "invoice_number", "INV-1").json()
    assert job["result"]["data"]["fields"][0]["value"] == "INV-1"


def test_text_only_job_cannot_be_corrected(api, invoice_pdf):
    client, _ = api
    job_id = wait(client, submit(client, invoice_pdf, extract_data=False).json()["id"])["id"]
    assert correct(client, job_id, "x", "y").status_code == 409


# --- page images ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mixed_pdf() -> bytes:
    with pymupdf.open() as d:
        draw_invoice(d.new_page())  # digital
        add_scanned(d)  # scanned
        return d.tobytes()


@pytest.mark.parametrize("mode, pages", [(None, [2]), ("scanned", [2]), ("all", [1, 2]), ("off", [])])
def test_page_images_reach_the_llm(api, mixed_pdf, mode, pages):
    client, factory = api
    factory.replies.append(INVOICE_REPLY)
    options = {"schema_name": "invoice"} | ({"page_images": mode} if mode else {})
    job = wait(client, submit(client, mixed_pdf, **options).json()["id"])
    assert job["status"] == "done", job["error"]
    [call] = factory.providers[-1].calls
    assert [i.page_number for i in call["images"]] == pages
    for image in call["images"]:
        pix = pymupdf.Pixmap(image.data)
        assert image.data[:2] == b"\xff\xd8" and max(pix.width, pix.height) <= 1568  # JPEG, capped


class BlindFactory(Factory):
    """Provider factory whose model cannot read images."""

    def __call__(self, llm):
        provider = super().__call__(llm)
        provider.vision = False
        return provider


def test_text_only_model_rejected_when_images_wanted(api, mixed_pdf):
    client, _ = api
    blind = BlindFactory()
    blind.replies.append(INVOICE_REPLY)
    client.app.state.manager.provider_factory = blind
    r = submit(client, mixed_pdf, schema_name="invoice", provider="ollama")
    assert r.status_code == 400 and "cannot read images" in r.json()["detail"]
    r = submit(client, mixed_pdf, schema_name="invoice", provider="ollama", page_images="off")
    assert r.status_code == 202
    assert wait(client, r.json()["id"])["status"] == "done"


def test_settings_list_page_image_modes(api):
    s = api[0].get("/settings").json()
    assert s["page_image_modes"] == ["off", "scanned", "all"] and s["default_page_images"] == "scanned"



# --- saving several corrections, filling in empty fields --------------------------------------


def test_corrections_are_saved_together_or_not_at_all(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    r = save(client, job_id, {"invoice_number": "INV-9", "total": "lots", "invoice_date": "soon"})
    assert r.status_code == 422
    errors = {tuple(d["loc"]): d["msg"] for d in r.json()["detail"]}
    assert set(errors) == {("total",), ("invoice_date",)}  # the culprits, not the good change
    # Short reasons for people: no model names, echoed input or docs links.
    assert errors[("total",)].startswith("Input should be a valid number")
    assert "pydantic" not in errors[("total",)] and "input_value" not in errors[("total",)]
    assert client.get(f"/jobs/{job_id}").json()["corrections"] == []  # nothing saved

    job = save(client, job_id, {"invoice_number": "INV-9", "total": 411}).json()
    assert {c["field"] for c in job["corrections"]} == {"invoice_number", "total"}


def test_empty_fields_are_listed_and_can_be_filled(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    job = client.get(f"/jobs/{job_id}").json()
    empty = {e["field"]: (e["type"], e["format"]) for e in job["empty_fields"]}
    assert empty["invoice_date"] == ("string", "date")
    assert empty["subtotal"] == ("number", None)
    assert empty["seller.name"] == ("string", None)  # inside an object the model left null
    assert "invoice_number" not in empty and "total" not in empty

    job = save(client, job_id, {"seller.name": "Steel Co", "subtotal": "380", "invoice_date": "2026-11-12"}).json()
    data = job["result"]["data"]
    assert data["seller"]["name"] == "Steel Co" and data["subtotal"] == 380.0
    assert data["invoice_date"] == "2026-11-12"
    filled = {c["field"]: c["original_value"] for c in job["corrections"]}
    assert filled == {"seller.name": None, "subtotal": None, "invoice_date": None}
    assert not {"seller.name", "subtotal"} & {e["field"] for e in job["empty_fields"]}

    # Reverting a filled-in field empties it again.
    job = client.delete(f"/jobs/{job_id}/corrections", params={"field": "seller.name"}).json()
    assert "seller.name" in {e["field"] for e in job["empty_fields"]}


def test_fields_outside_the_schema_cannot_be_added(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    r = save(client, job_id, {"seller.website": "example.test"})
    assert r.status_code == 422 and "no such field" in r.text


def test_free_form_empty_entries_can_be_filled(api, invoice_pdf):
    client, factory = api
    reply = {
        "data": {"fields": [{"name": "po_number", "value": None}]},
        "sources": [],
    }
    factory.replies.append(reply)
    job_id = wait(client, submit(client, invoice_pdf, instructions="the PO number").json()["id"])["id"]
    job = client.get(f"/jobs/{job_id}").json()
    assert job["empty_fields"] == [{"field": "po_number", "type": "string", "format": None}]
    job = correct(client, job_id, "po_number", "PO-77").json()
    assert job["result"]["data"]["fields"][0]["value"] == "PO-77" and job["empty_fields"] == []


# --- invoice checks ------------------------------------------------------------------------


def test_invoice_jobs_carry_checks_that_follow_corrections(api, invoice_pdf):
    client, factory = api
    job_id = done_invoice_job(client, factory, invoice_pdf)
    checks = {c["code"]: c for c in client.get(f"/jobs/{job_id}").json()["invoice_checks"]}
    required = checks["required"]
    assert required["status"] == "failed"
    assert [p["fields"] for p in required["problems"]] == [["invoice_date"], ["seller.name"]]

    job = save(client, job_id, {"invoice_date": "2026-11-12", "seller.name": "Steel Co"}).json()
    checks = {c["code"]: c for c in job["invoice_checks"]}
    assert checks["required"]["status"] == "passed"


def test_other_jobs_have_no_invoice_checks(api, invoice_pdf):
    client, factory = api
    factory.replies.append({"data": {"fields": []}, "sources": []})
    job = wait(client, submit(client, invoice_pdf, instructions="the PO number").json()["id"])
    assert job["invoice_checks"] is None


# --- vendors and duplicate invoices --------------------------------------------------------


def invoice_reply(
    number="INV-1", total=410.0, date="2026-11-12", vendor="Steel Co", tax_id=None, currency="EUR", due=None
):
    data = {"invoice_number": number, "invoice_date": date, "total": total, "currency": currency, "line_items": []}
    if due:
        data["due_date"] = due
    if vendor or tax_id:
        data["seller"] = {"name": vendor, "tax_id": tax_id}
    return {"data": data, "sources": []}


def invoice(api, pdf, **fields) -> dict:
    client, factory = api
    factory.replies.clear()  # every provider copies the queue, so an old reply would be used again
    job_id = done_invoice_job(client, factory, pdf, reply=invoice_reply(**fields))
    return client.get(f"/jobs/{job_id}").json()


def duplicates(client, job_id) -> dict[str, str]:
    return {d["job_id"]: d["level"] for d in client.get(f"/jobs/{job_id}").json()["duplicates"]}


def test_a_vendor_written_differently_is_still_one_vendor(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="1", vendor="Steel Co", tax_id="GB 123 456 789")
    b = invoice(api, invoice_pdf, number="2", vendor="STEEL COMPANY LTD", tax_id=None)  # matched by name
    c = invoice(api, invoice_pdf, number="3", vendor="Something Else", tax_id="gb123456789")  # matched by tax ID
    d = invoice(api, invoice_pdf, number="4", vendor="Other Supplies")
    vendor_ids = [j["vendor"]["vendor"]["id"] for j in (a, b, c, d)]
    assert vendor_ids[0] == vendor_ids[1] == vendor_ids[2] != vendor_ids[3]
    assert a["vendor"]["confirmed"] is False

    vendors = {v["id"]: v for v in client.get("/vendors").json()}
    assert vendors[vendor_ids[0]]["invoice_count"] == 3 and vendors[vendor_ids[3]]["invoice_count"] == 1
    assert vendors[vendor_ids[0]]["tax_id"] == "GB 123 456 789"  # learned, though the first invoice had it already
    listing = client.get(f"/vendors/{vendor_ids[0]}").json()
    assert {i["job_id"] for i in listing["invoices"]} == {a["id"], b["id"], c["id"]}
    assert client.get("/vendors/999999").status_code == 404


def test_tax_id_learned_from_a_later_invoice(api, invoice_pdf):
    client, _ = api
    invoice(api, invoice_pdf, number="1", vendor="Steel Co", tax_id=None)
    b = invoice(api, invoice_pdf, number="2", vendor="Steel Co Ltd", tax_id="DE 999 888 777")
    (vendor,) = client.get("/vendors").json()
    assert vendor["tax_id"] == "DE 999 888 777" and vendor["id"] == b["vendor"]["vendor"]["id"]


def test_different_tax_ids_are_different_vendors_even_with_the_same_name(api, invoice_pdf):
    a = invoice(api, invoice_pdf, number="1", vendor="Steel Co", tax_id="GB 111 111 111")
    b = invoice(api, invoice_pdf, number="2", vendor="Steel Co", tax_id="GB 222 222 222")
    assert a["vendor"]["vendor"]["id"] != b["vendor"]["vendor"]["id"]


def test_duplicates_are_found_at_three_levels_and_both_ways(api, invoice_pdf):
    client, _ = api
    first = invoice(api, invoice_pdf, number="INV-0042", total=410.0)
    exact = invoice(api, invoice_pdf, number="inv 42", total=410.0)
    clash = invoice(api, invoice_pdf, number="42", total=450.0)  # same number, other total
    likely = invoice(api, invoice_pdf, number="77", total=410.0)  # other number, same total and date
    other = invoice(api, invoice_pdf, number="99", total=12.0, date="2026-01-01")
    foreign = invoice(api, invoice_pdf, number="42", total=410.0, currency="USD")

    assert first["duplicates"] == []  # nothing came before it
    got = duplicates(client, first["id"])
    assert got == {exact["id"]: "exact", clash["id"]: "possible", likely["id"]: "likely"}
    assert [d["level"] for d in client.get(f"/jobs/{first['id']}").json()["duplicates"]] == [
        "exact", "likely", "possible",
    ]  # fmt: skip
    # Looked at from the other side.
    assert duplicates(client, exact["id"])[first["id"]] == "exact"
    assert duplicates(client, other["id"]) == {} and duplicates(client, foreign["id"]) == {}
    dup = client.get(f"/jobs/{first['id']}").json()["duplicates"][0]
    assert dup["filename"] and dup["invoice_number"] == "inv 42" and dup["total"] == 410.0


def test_a_correction_moves_an_invoice_in_or_out_of_a_duplicate_group(api, invoice_pdf):
    client, _ = api
    first = invoice(api, invoice_pdf, number="42")
    second = invoice(api, invoice_pdf, number="43", date="2026-12-01")
    assert duplicates(client, first["id"]) == {}

    save(client, second["id"], {"invoice_number": "42"})  # OCR had misread it
    assert duplicates(client, first["id"]) == {second["id"]: "exact"}
    client.delete(f"/jobs/{second['id']}/corrections", params={"field": "invoice_number"})
    assert duplicates(client, first["id"]) == {}

    # Correcting the seller moves the invoice to another vendor.
    save(client, second["id"], {"seller.name": "Brand New Ltd"})
    assert client.get(f"/jobs/{second['id']}").json()["vendor"]["vendor"]["name"] == "Brand New Ltd"
    assert len(client.get("/vendors").json()) == 2


def test_dismissed_duplicates_stay_listed_but_marked(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="42")
    b = invoice(api, invoice_pdf, number="42")
    r = client.put(f"/jobs/{a['id']}/duplicates/{b['id']}/dismissal")
    assert r.status_code == 200 and r.json()["duplicates"][0]["dismissed"] is True
    assert client.get(f"/jobs/{b['id']}").json()["duplicates"][0]["dismissed"] is True  # for both
    r = client.delete(f"/jobs/{b['id']}/duplicates/{a['id']}/dismissal")
    assert r.json()["duplicates"][0]["dismissed"] is False
    assert client.put(f"/jobs/{a['id']}/duplicates/{'0' * 32}/dismissal").status_code == 404


def test_a_similar_vendor_is_suggested_not_merged(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="1", vendor="Nordic Metals", total=99.0)
    b = invoice(api, invoice_pdf, number="2", vendor="Nordic Metal Works", total=99.0)
    assert b["vendor"]["vendor"]["id"] != a["vendor"]["vendor"]["id"]
    assert b["vendor"]["suggestion"]["id"] == a["vendor"]["vendor"]["id"]
    assert duplicates(client, b["id"]) == {a["id"]: "possible"}  # same total and date, similar vendor


def test_the_reviewer_can_confirm_change_or_create_the_vendor(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="1", vendor="Nordic Metals")
    b = invoice(api, invoice_pdf, number="2", vendor="Nordic Metal Works")
    vendor_a = a["vendor"]["vendor"]["id"]

    job = client.put(f"/jobs/{b['id']}/vendor", json={"vendor_id": vendor_a}).json()
    assert job["vendor"] == {"vendor": job["vendor"]["vendor"], "confirmed": True, "suggestion": None}
    assert job["vendor"]["vendor"]["id"] == vendor_a
    assert len(client.get("/vendors").json()) == 1  # b's own vendor was left with nothing and is gone

    save(client, b["id"], {"seller.name": "Completely Different"})  # the choice sticks
    assert client.get(f"/jobs/{b['id']}").json()["vendor"]["vendor"]["id"] == vendor_a

    job = client.put(f"/jobs/{b['id']}/vendor", json={"name": "Nordic Group"}).json()
    assert job["vendor"]["vendor"]["name"] == "Nordic Group" and job["vendor"]["confirmed"] is True
    assert len(client.get("/vendors").json()) == 2

    put = lambda body: client.put(f"/jobs/{b['id']}/vendor", json=body)
    assert put({}).status_code == 422 and put({"vendor_id": 1, "name": "x"}).status_code == 422
    assert put({"vendor_id": 99999}).status_code == 404


def test_vendor_endpoints_need_an_invoice_job_with_data(api, invoice_pdf):
    client, factory = api
    factory.replies.append({"data": {"fields": []}, "sources": []})
    other = wait(client, submit(client, invoice_pdf, instructions="the PO number").json()["id"])
    assert other["vendor"] is None and other["duplicates"] is None
    assert client.put(f"/jobs/{other['id']}/vendor", json={"name": "X"}).status_code == 409


def test_deleting_an_invoice_removes_its_vendor_and_duplicate_flags(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="42", vendor="Only Here Ltd")
    b = invoice(api, invoice_pdf, number="42", vendor="Steel Co")
    c = invoice(api, invoice_pdf, number="42", vendor="Steel Co")
    assert client.delete(f"/jobs/{a['id']}").status_code == 204
    assert [v["name"] for v in client.get("/vendors").json()] == ["Steel Co"]  # its vendor went with it
    assert client.delete(f"/jobs/{c['id']}").status_code == 204
    assert duplicates(client, b["id"]) == {}


def test_invoices_finished_before_indexing_are_indexed_on_startup(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    settings = with_data_dir(settings, tmp_path)
    factory = Factory()
    with TestClient(create_app(settings, factory, engine)) as client:
        a = invoice((client, factory), invoice_pdf, number="42")
        b = invoice((client, factory), invoice_pdf, number="42")
        before = client.get(f"/jobs/{b['id']}").json()
        with client.app.state.manager.store.transaction() as db:  # as if made by an older version
            db.execute("DELETE FROM invoice_index")
        assert client.get(f"/jobs/{b['id']}").json()["duplicates"] is None

    with TestClient(create_app(settings, Factory(), engine)) as client:
        after = client.get(f"/jobs/{b['id']}").json()
        assert after["duplicates"] == before["duplicates"] == [
            {**before["duplicates"][0], "job_id": a["id"]},
        ]


# --- review: approve, reject, reopen, the queue ----------------------------------------------


def post(client, job_id, action, **body):
    return client.post(f"/jobs/{job_id}/{action}", json=body or None)


def kinds(job) -> list[str]:
    return [e["kind"] for e in job["review"]["events"]]


def test_a_new_invoice_waits_for_review_and_can_be_approved(api, invoice_pdf):
    client, _ = api
    job = invoice(api, invoice_pdf)
    assert job["review"]["status"] == "needs_review" and job["review"]["blockers"] == []
    assert kinds(job) == ["extracted"]

    approved = post(client, job["id"], "approve").json()
    assert approved["review"]["status"] == "approved" and approved["review"]["decided_at"]
    assert kinds(approved) == ["extracted", "approved"]
    assert post(client, job["id"], "approve").status_code == 409  # already decided


def test_approval_locks_the_invoice_until_it_is_reopened(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="1")
    b = invoice(api, invoice_pdf, number="1")
    post(client, a["id"], "approve", override_note="same invoice")  # blocked by b: needs the note
    jid = a["id"]
    assert save(client, jid, {"invoice_number": "2"}).status_code == 409
    assert client.delete(f"/jobs/{jid}/corrections", params={"field": "invoice_number"}).status_code == 409
    assert client.put(f"/jobs/{jid}/vendor", json={"name": "Other"}).status_code == 409
    assert client.put(f"/jobs/{jid}/duplicates/{b['id']}/dismissal").status_code == 409
    assert "approved" in save(client, jid, {"invoice_number": "2"}).json()["detail"]

    assert post(client, jid, "reopen").json()["review"]["status"] == "needs_review"
    assert save(client, jid, {"invoice_number": "2"}).status_code == 200
    assert post(client, jid, "reopen").status_code == 409  # not decided


def test_failed_checks_block_approval_unless_overridden_with_a_note(api, invoice_pdf):
    client, _ = api
    job = invoice(api, invoice_pdf, vendor=None)  # no seller name: a required field
    (blocker,) = job["review"]["blockers"]
    assert blocker["kind"] == "check" and blocker["fields"] == ["seller.name"]

    r = post(client, job["id"], "approve")
    assert r.status_code == 409
    assert r.json()["detail"][0]["type"] == "blocked" and "seller name" in r.json()["detail"][0]["msg"]
    assert post(client, job["id"], "approve", override_note="   ").status_code == 409  # a blank note is no note

    done = post(client, job["id"], "approve", override_note="Vendor name is blank on the original").json()
    assert done["review"]["status"] == "approved"
    assert done["review"]["note"] == "Vendor name is blank on the original"
    approved = done["review"]["events"][-1]
    assert approved["kind"] == "approved" and "seller name" in approved["detail"]["overrode"][0]

    # Filling in the field clears the blocker, so no note is needed.
    other = invoice(api, invoice_pdf, number="2", vendor=None)
    save(client, other["id"], {"seller.name": "Steel Co"})
    assert client.get(f"/jobs/{other['id']}").json()["review"]["blockers"] == []
    assert post(client, other["id"], "approve").status_code == 200


def test_an_undismissed_exact_duplicate_blocks_approval(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="42")
    b = invoice(api, invoice_pdf, number="42")
    (blocker,) = client.get(f"/jobs/{b['id']}").json()["review"]["blockers"]
    assert blocker["kind"] == "duplicate" and a["filename"] in blocker["message"]
    assert post(client, b["id"], "approve").status_code == 409

    client.put(f"/jobs/{b['id']}/duplicates/{a['id']}/dismissal")  # looked at: not a duplicate
    assert client.get(f"/jobs/{b['id']}").json()["review"]["blockers"] == []
    assert post(client, b["id"], "approve").status_code == 200
    # A likely or possible duplicate never blocks.
    c = invoice(api, invoice_pdf, number="43", total=410.0)
    assert duplicates(client, c["id"])[a["id"]] == "likely"
    assert post(client, c["id"], "approve").status_code == 200


def test_rejecting_needs_a_reason_and_removes_the_invoice_from_duplicate_checks(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="42")
    b = invoice(api, invoice_pdf, number="42")
    assert duplicates(client, a["id"]) == {b["id"]: "exact"}

    assert post(client, b["id"], "reject").status_code == 422
    assert post(client, b["id"], "reject", reason="  ").status_code == 422
    job = post(client, b["id"], "reject", reason="Sent twice by the vendor").json()
    assert job["review"]["status"] == "rejected" and job["review"]["note"] == "Sent twice by the vendor"
    assert kinds(job) == ["extracted", "rejected"]
    assert duplicates(client, a["id"]) == {}  # a rejected invoice is not compared against
    assert save(client, b["id"], {"invoice_number": "7"}).status_code == 409

    assert post(client, b["id"], "reopen").status_code == 200
    assert duplicates(client, a["id"]) == {b["id"]: "exact"}


def test_the_history_records_corrections_vendor_changes_and_dismissals(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="42")
    b = invoice(api, invoice_pdf, number="42")
    save(client, a["id"], {"total": 500})
    client.delete(f"/jobs/{a['id']}/corrections", params={"field": "total"})
    client.put(f"/jobs/{a['id']}/vendor", json={"name": "Brand New Ltd"})
    client.put(f"/jobs/{a['id']}/duplicates/{b['id']}/dismissal")
    client.delete(f"/jobs/{a['id']}/duplicates/{b['id']}/dismissal")
    events = client.get(f"/jobs/{a['id']}").json()["review"]["events"]
    assert [e["kind"] for e in events] == [
        "extracted", "corrected", "corrected", "vendor_changed", "duplicate_dismissed", "duplicate_restored",
    ]  # fmt: skip
    assert events[1]["detail"]["changes"] == [{"field": "total", "from": 410.0, "to": 500.0}]
    assert events[2]["detail"]["changes"] == [{"field": "total", "from": 500.0, "to": 410.0}]
    assert events[3]["detail"] == {"vendor": "Brand New Ltd"}
    assert events[4]["detail"] == {"other": b["filename"]}


def test_the_review_endpoints_need_an_invoice_job(api, invoice_pdf):
    client, factory = api
    factory.replies.append({"data": {"fields": []}, "sources": []})
    other = wait(client, submit(client, invoice_pdf, instructions="the PO number").json()["id"])
    assert other["review"] is None
    assert post(client, other["id"], "approve").status_code == 409
    assert post(client, other["id"], "reject", reason="x").status_code == 409
    assert post(client, other["id"], "reopen").status_code == 409
    assert post(client, "0" * 32, "approve").status_code == 404


def test_the_queue_filters_searches_and_sorts(api, invoice_pdf):
    client, _ = api
    a = invoice(api, invoice_pdf, number="A-1", vendor="Steel Co", total=100.0, date="2026-10-01", due="2026-12-01")
    b = invoice(api, invoice_pdf, number="B-2", vendor="Acme Ltd", total=300.0, date="2026-11-01", due="2026-11-15")
    c = invoice(api, invoice_pdf, number="C-3", vendor="Zeta Inc", total=200.0, date="2026-09-01")  # no due date
    post(client, b["id"], "approve")
    post(client, c["id"], "reject", reason="not ours")

    def queue(**params):
        r = client.get("/invoices", params=params)
        assert r.status_code == 200
        return [i["job_id"] for i in r.json()["items"]]

    assert client.get("/invoices").json()["counts"] == {"needs_review": 1, "approved": 1, "rejected": 1, "exported": 0}
    assert queue(status="needs_review") == [a["id"]] and queue(status="approved") == [b["id"]]
    assert queue(q="acme") == [b["id"]] and queue(q="c-3") == [c["id"]] and queue(q="zzz") == []
    assert queue(sort="due") == [b["id"], a["id"], c["id"]]  # soonest first, none last
    assert queue(sort="date") == [b["id"], a["id"], c["id"]]  # newest invoice date first
    assert queue(sort="total") == [b["id"], c["id"], a["id"]]
    assert queue(sort="vendor") == [b["id"], a["id"], c["id"]]
    assert queue(sort="recent") == [c["id"], b["id"], a["id"]]
    assert client.get("/invoices", params={"sort": "nonsense"}).status_code == 422

    row = next(i for i in client.get("/invoices").json()["items"] if i["job_id"] == a["id"])
    assert row | {"created_at": None} == {
        "job_id": a["id"], "filename": a["filename"], "status": "needs_review", "vendor_id": row["vendor_id"],
        "vendor_name": "Steel Co", "invoice_number": "A-1", "invoice_date": "2026-10-01", "due_date": "2026-12-01",
        "total": 100.0, "currency": "EUR", "check_errors": 0, "check_warnings": 0, "created_at": None,
    }  # fmt: skip


def test_the_queue_counts_failed_checks(api, invoice_pdf):
    client, _ = api
    job = invoice(api, invoice_pdf, vendor=None, currency="")  # a missing seller (error) and currency (warning)
    (row,) = client.get("/invoices").json()["items"]
    assert row["job_id"] == job["id"] and row["check_errors"] == 1 and row["check_warnings"] == 1
    save(client, job["id"], {"seller.name": "Steel Co"})
    (row,) = client.get("/invoices").json()["items"]
    assert row["check_errors"] == 0 and row["check_warnings"] == 1


def test_decisions_survive_a_restart(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    settings = with_data_dir(settings, tmp_path)
    factory = Factory()
    with TestClient(create_app(settings, factory, engine)) as client:
        job = invoice((client, factory), invoice_pdf)
        post(client, job["id"], "approve")
        before = client.get(f"/jobs/{job['id']}").json()
    with TestClient(create_app(settings, Factory(), engine)) as client:
        assert client.get(f"/jobs/{job['id']}").json()["review"] == before["review"]


# --- export ------------------------------------------------------------------------------------


def read_zip(content: bytes) -> dict[str, list[dict[str, str]]]:
    import csv
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return {
            name: list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"), newline="")))
            for name in archive.namelist()
        }


def approved_invoice(api, pdf, **fields) -> dict:
    client, _ = api
    job = invoice(api, pdf, **fields)
    assert post(client, job["id"], "approve").status_code == 200
    return job


def test_exporting_approved_invoices_marks_them_exported_and_builds_the_files(api, invoice_pdf):
    client, _ = api
    a = approved_invoice(api, invoice_pdf, number="1", vendor="Steel Co", total=410.0)
    approved_invoice(api, invoice_pdf, number="2", vendor="STEEL COMPANY LTD", total=99.5)
    waiting = invoice(api, invoice_pdf, number="3")
    assert client.get("/exports").json() == []

    r = client.post("/exports")
    assert r.status_code == 201 and r.json()["count"] == 2
    export_id = r.json()["id"]
    assert client.get("/invoices").json()["counts"] == {"needs_review": 1, "approved": 0, "rejected": 0, "exported": 2}
    done = client.get(f"/jobs/{a['id']}").json()
    assert done["review"]["status"] == "exported" and kinds(done) == ["extracted", "approved", "exported"]
    assert done["review"]["events"][-1]["detail"] == {"export": export_id}
    assert client.get(f"/jobs/{waiting['id']}").json()["review"]["status"] == "needs_review"
    assert client.post("/exports").status_code == 409  # nothing approved is left

    r = client.get(f"/exports/{export_id}/download")
    assert r.headers["content-type"] == "application/zip"
    assert f"invoices-export-{export_id}-" in r.headers["content-disposition"] and ".zip" in r.headers["content-disposition"]
    files = read_zip(r.content)
    assert [row["invoice_number"] for row in files["invoices.csv"]] == ["1", "2"]  # approval order
    assert {row["vendor_name"] for row in files["invoices.csv"]} == {"Steel Co"}  # one vendor, written once
    assert files["invoices.csv"][1]["seller_name"] == "STEEL COMPANY LTD" and files["invoices.csv"][1]["total"] == "99.50"
    assert files["lines.csv"] == []  # these invoices have no line items

    j = client.get(f"/exports/{export_id}/download", params={"format": "json"})
    assert j.headers["content-type"] == "application/json" and ".json" in j.headers["content-disposition"]
    doc = j.json()
    assert doc["export_id"] == export_id and [i["data"]["invoice_number"] for i in doc["invoices"]] == ["1", "2"]
    assert client.get(f"/exports/{export_id}/download", params={"format": "xml"}).status_code == 422
    assert client.get("/exports/999/download").status_code == 404
    # Downloading again gives the very same file.
    assert client.get(f"/exports/{export_id}/download").content == r.content


def test_corrections_are_in_the_export_and_exported_invoices_stay_locked(api, invoice_pdf):
    client, _ = api
    job = invoice(api, invoice_pdf, number="OCR-0", total=410.0)
    save(client, job["id"], {"invoice_number": "INV-9", "total": 415.5})
    post(client, job["id"], "approve")
    export_id = client.post("/exports").json()["id"]
    (row,) = read_zip(client.get(f"/exports/{export_id}/download").content)["invoices.csv"]
    assert row["invoice_number"] == "INV-9" and row["total"] == "415.50"  # the corrected values, not the OCR's

    assert save(client, job["id"], {"invoice_number": "X"}).status_code == 409
    assert post(client, job["id"], "reopen").status_code == 409  # what went out cannot be quietly changed
    assert post(client, job["id"], "reject", reason="x").status_code == 409


def test_chosen_invoices_can_be_exported_and_exported_again(api, invoice_pdf):
    client, _ = api
    a = approved_invoice(api, invoice_pdf, number="1")
    b = approved_invoice(api, invoice_pdf, number="2")
    first = client.post("/exports", json={"job_ids": [a["id"]]})
    assert first.json()["count"] == 1
    assert client.get(f"/jobs/{b['id']}").json()["review"]["status"] == "approved"  # b was not chosen

    again = client.post("/exports", json={"job_ids": [a["id"], b["id"]]})  # a new file with a already exported
    assert again.status_code == 201 and again.json()["count"] == 2
    assert [e["id"] for e in client.get("/exports").json()] == [again.json()["id"], first.json()["id"]]  # newest first
    assert client.get(f"/jobs/{a['id']}").json()["review"]["status"] == "exported"
    assert kinds(client.get(f"/jobs/{a['id']}").json()).count("exported") == 2


def test_only_approved_invoices_can_be_exported(api, invoice_pdf):
    client, _ = api
    waiting = invoice(api, invoice_pdf, number="1")
    r = client.post("/exports", json={"job_ids": [waiting["id"]]})
    assert r.status_code == 422 and "not approved" in r.json()["detail"]
    assert client.post("/exports", json={"job_ids": ["0" * 32]}).status_code == 404
    assert client.post("/exports", json={"job_ids": []}).status_code == 422
    assert client.get("/exports").json() == []  # nothing was recorded
    assert client.get(f"/jobs/{waiting['id']}").json()["review"]["status"] == "needs_review"


def test_a_deleted_invoice_drops_out_of_an_export_and_exports_survive_a_restart(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    settings = with_data_dir(settings, tmp_path)
    factory = Factory()
    with TestClient(create_app(settings, factory, engine)) as client:
        api = (client, factory)
        a = approved_invoice(api, invoice_pdf, number="1")
        b = approved_invoice(api, invoice_pdf, number="2")
        export_id = client.post("/exports").json()["id"]
        assert client.delete(f"/jobs/{b['id']}").status_code == 204
        files = read_zip(client.get(f"/exports/{export_id}/download").content)
        assert [r["invoice_number"] for r in files["invoices.csv"]] == ["1"]
        assert client.get("/exports").json()[0]["count"] == 1

    with TestClient(create_app(settings, Factory(), engine)) as client:
        assert client.get("/exports").json()[0]["id"] == export_id
        assert client.get(f"/jobs/{a['id']}").json()["review"]["status"] == "exported"
        assert read_zip(client.get(f"/exports/{export_id}/download").content)["invoices.csv"][0]["invoice_number"] == "1"


def test_email_intake_is_off_by_default(api):
    client, _ = api
    status = client.get("/email").json()
    assert status["enabled"] is False and status["recent"] == [] and status["last_error"] is None
    assert client.post("/email/poll").status_code == 409


# --- running a failed job again ----------------------------------------------------------------


def test_a_failed_job_can_be_processed_again_and_uses_the_current_settings(api, invoice_pdf):
    client, factory = api
    factory.replies.append(LLMRefusal("declined"))
    failed = wait(client, submit(client, invoice_pdf, schema_name="invoice").json()["id"])
    assert failed["status"] == "failed" and failed["error"]

    factory.replies.clear()
    factory.replies.append(invoice_reply(number="INV-9"))
    r = client.post(f"/jobs/{failed['id']}/rerun")
    assert r.status_code == 200 and r.json()["error"] is None and r.json()["status"] != "failed"
    job = wait(client, failed["id"])
    assert job["status"] == "done" and job["id"] == failed["id"]  # the same job, not a new one
    assert job["result"]["data"]["invoice_number"] == "INV-9"
    assert [j["id"] for j in client.get("/jobs").json()].count(failed["id"]) == 1
    assert client.get("/invoices").json()["counts"]["needs_review"] == 1  # now in the review queue


def test_only_failed_jobs_can_be_processed_again(api, invoice_pdf):
    client, factory = api
    factory.replies.append(invoice_reply())
    done = wait(client, submit(client, invoice_pdf, schema_name="invoice").json()["id"])
    assert client.post(f"/jobs/{done['id']}/rerun").status_code == 409
    assert client.post(f"/jobs/{'0' * 32}/rerun").status_code == 404


def test_processing_again_reports_an_unusable_llm_and_keeps_the_job_failed(base_settings, invoice_pdf, tmp_path):
    settings, engine = base_settings
    settings = with_data_dir(settings, tmp_path)
    factory = Factory()
    broken = {"on": False}

    def provider(llm):
        if broken["on"]:
            raise RuntimeError("no API key")
        return factory(llm)

    factory.replies.append(LLMRefusal("declined"))
    with TestClient(create_app(settings, provider, engine)) as client:
        failed = wait(client, submit(client, invoice_pdf, schema_name="invoice").json()["id"])
        broken["on"] = True
        r = client.post(f"/jobs/{failed['id']}/rerun")
        assert r.status_code == 422 and "no API key" in r.json()["detail"]
        assert client.get(f"/jobs/{failed['id']}").json()["status"] == "failed"
