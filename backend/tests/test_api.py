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
