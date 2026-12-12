"""What stands in the way of approving an invoice.

Two things block approval: a failed check of error severity (the numbers do not add
up, a required field is missing) and an exact duplicate nobody has dismissed. A
reviewer may approve anyway by saying why; the reason goes in the invoice's history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ocr_pipeline.invoices.checks import InvoiceCheck
from ocr_pipeline.invoices.registry import Duplicate


@dataclass(frozen=True)
class Blocker:
    kind: Literal["check", "duplicate"]
    message: str
    fields: list[str] = field(default_factory=list)  # fields to look at, for a check


def find_blockers(checks: list[InvoiceCheck], duplicates: list[Duplicate]) -> list[Blocker]:
    blockers = [
        Blocker("check", f"{check.label}: {problem.message}", problem.fields)
        for check in checks
        if check.status == "failed" and check.severity == "error"
        for problem in check.problems
    ]
    blockers += [
        Blocker("duplicate", f"Duplicate of {d.filename}: {d.reason}")
        for d in duplicates
        if d.level == "exact" and not d.dismissed
    ]
    return blockers
