"""Consistency checks on extracted invoice data.

Each check looks at the (corrected) data only, so it can be re-run after every
saved correction. A check fails with one or more problems, each naming the
fields involved so a reviewer can jump to them; it is skipped when the values
it needs are missing (the "required fields" check reports those).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel

CheckStatus = Literal["passed", "failed", "skipped"]
Severity = Literal["error", "warning"]

# Printed amounts are rounded to cents; allow that much difference per comparison.
CENT = 0.01
_EPS = 1e-9

REQUIRED = {
    "invoice_number": "invoice number",
    "invoice_date": "invoice date",
    "seller.name": "seller name",
    "total": "total",
}


class CheckProblem(BaseModel):
    message: str
    fields: list[str]  # JSON paths, e.g. "line_items[0].amount"


class InvoiceCheck(BaseModel):
    code: str
    label: str
    severity: Severity  # how bad a failure is: errors block approval later, warnings do not
    status: CheckStatus
    note: str | None = None  # why it was skipped
    problems: list[CheckProblem] = []


def check_invoice(data: dict[str, Any]) -> list[InvoiceCheck]:
    """Run every check on invoice data shaped like ``ocr_pipeline.schemas.Invoice``."""
    return [
        _required(data),
        _line_amounts(data),
        _lines_add_up(data),
        _total_adds_up(data),
        _due_after_issue(data),
        _currency(data),
    ]


# --- the checks ---------------------------------------------------------------------------


def _required(data: dict) -> InvoiceCheck:
    missing = [
        CheckProblem(message=f"The {label} is missing.", fields=[path])
        for path, label in REQUIRED.items()
        if _blank(_get(data, path))
    ]
    return _result("required", "Required fields", "error", missing)


def _line_amounts(data: dict) -> InvoiceCheck:
    label = "Line amounts (quantity × unit price)"
    problems, checked = [], 0
    for i, line in enumerate(_lines(data)):
        q, p, a = _num(line.get("quantity")), _num(line.get("unit_price")), _num(line.get("amount"))
        if q is None or p is None or a is None:
            continue
        checked += 1
        expected = round(q * p, 2)
        if abs(expected - a) > CENT + _EPS:
            base = f"line_items[{i}]"
            problems.append(
                CheckProblem(
                    message=f"Line {i + 1}: {_plain(q)} × {_plain(p)} = {_money(expected)}, but the amount is {_money(a)}.",
                    fields=[f"{base}.quantity", f"{base}.unit_price", f"{base}.amount"],
                )
            )
    if not checked:
        return _skipped("line_amounts", label, "error", "No line has a quantity, unit price and amount.")
    return _result("line_amounts", label, "error", problems)


def _lines_add_up(data: dict) -> InvoiceCheck:
    label = "Lines add up to the subtotal"
    lines = _lines(data)
    if not lines:
        return _skipped("lines_sum", label, "error", "The invoice has no line items.")
    amounts = [_num(line.get("amount")) for line in lines]
    if any(a is None for a in amounts):
        return _skipped("lines_sum", label, "error", "Some lines have no amount.")

    subtotal, tax, total = _num(data.get("subtotal")), _num(data.get("tax_total")), _num(data.get("total"))
    if subtotal is not None:
        target, path, name = subtotal, "subtotal", "subtotal"
    elif total is not None and not tax:
        target, path, name = total, "total", "total"  # no subtotal or tax: the lines make up the total
    else:
        return _skipped("lines_sum", label, "error", "There is no subtotal to compare with.")

    found = sum(amounts)  # type: ignore[arg-type]
    if abs(found - target) <= _sum_tolerance(len(amounts)):
        return _result("lines_sum", label, "error", [])
    fields = [f"line_items[{i}].amount" for i in range(len(lines))] + [path]
    message = f"The line amounts add up to {_money(found)}, but the {name} is {_money(target)}."
    return _result("lines_sum", label, "error", [CheckProblem(message=message, fields=fields)])


def _total_adds_up(data: dict) -> InvoiceCheck:
    label = "Subtotal + tax = total"
    subtotal, tax, total = _num(data.get("subtotal")), _num(data.get("tax_total")), _num(data.get("total"))
    if subtotal is None or total is None:
        return _skipped("total_sum", label, "error", "The subtotal or total is missing.")
    expected = subtotal + (tax or 0)
    if abs(expected - total) <= CENT + _EPS:
        return _result("total_sum", label, "error", [])
    if tax is None:
        message = f"The subtotal is {_money(subtotal)} and the total {_money(total)}, and no tax was found."
    else:
        message = f"{_money(subtotal)} + {_money(tax)} tax = {_money(expected)}, but the total is {_money(total)}."
    fields = ["subtotal", "tax_total", "total"]
    return _result("total_sum", label, "error", [CheckProblem(message=message, fields=fields)])


def _due_after_issue(data: dict) -> InvoiceCheck:
    label = "Due date is not before the invoice date"
    issued, due = _date(data.get("invoice_date")), _date(data.get("due_date"))
    if issued is None or due is None:
        return _skipped("due_date", label, "warning", "The invoice date or due date is missing.")
    if due >= issued:
        return _result("due_date", label, "warning", [])
    message = f"The invoice is due on {due.isoformat()}, before it was issued on {issued.isoformat()}."
    return _result("due_date", label, "warning", [CheckProblem(message=message, fields=["invoice_date", "due_date"])])


def _currency(data: dict) -> InvoiceCheck:
    label = "Currency is known"
    currency = data.get("currency")
    if _blank(currency):
        problem = CheckProblem(message="No currency was found.", fields=["currency"])
    elif not (isinstance(currency, str) and len(currency) == 3 and currency.isalpha() and currency.isupper()):
        problem = CheckProblem(message=f"{currency!r} is not a 3-letter currency code such as USD.", fields=["currency"])
    else:
        return _result("currency", label, "warning", [])
    return _result("currency", label, "warning", [problem])


# --- helpers ------------------------------------------------------------------------------


def _result(code: str, label: str, severity: Severity, problems: list[CheckProblem]) -> InvoiceCheck:
    status: CheckStatus = "failed" if problems else "passed"
    return InvoiceCheck(code=code, label=label, severity=severity, status=status, problems=problems)


def _skipped(code: str, label: str, severity: Severity, note: str) -> InvoiceCheck:
    return InvoiceCheck(code=code, label=label, severity=severity, status="skipped", note=note)


def _get(data: dict, path: str) -> Any:
    node: Any = data
    for key in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _lines(data: dict) -> list[dict]:
    lines = data.get("line_items")
    return [line for line in lines if isinstance(line, dict)] if isinstance(lines, list) else []


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _date(value: Any) -> date | None:
    try:
        return date.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _sum_tolerance(n: int) -> float:
    # Each printed line amount may be off by up to half a cent from the unrounded one.
    return max(CENT, 0.005 * n) + _EPS


def _money(x: float) -> str:
    return f"{x:,.2f}"


def _plain(x: float) -> str:
    return f"{x:,.4f}".rstrip("0").rstrip(".")
