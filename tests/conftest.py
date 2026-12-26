from __future__ import annotations

import random
import shutil
from datetime import date
from pathlib import Path

import pytest

from data_gen.build import REF_DATE, make_payslip, make_person
from data_gen.documents import render_id, render_payslip, save_document

HAS_TESSERACT = shutil.which("tesseract") is not None


@pytest.fixture(scope="session")
def applicant():
    rng = random.Random(3)
    person = make_person(rng, age=35)
    slip = make_payslip(rng, person.ho_ten, (20_000_000, 20_000_001))
    return person, slip


@pytest.fixture(scope="session")
def doc_dir(tmp_path_factory, applicant):
    """Clean specimen documents (+ .gt.json sidecars) for one eligible applicant."""
    d = tmp_path_factory.mktemp("docs")
    person, slip = applicant
    img, lines, fields = render_id(person)
    save_document(img, lines, fields, "id_doc", d / "id_doc.jpg")
    img, lines, fields = render_payslip(slip)
    save_document(img, lines, fields, "payslip", d / "payslip.jpg")
    return d


@pytest.fixture()
def ref_date() -> date:
    return REF_DATE


def docs_for(d: Path) -> list[dict]:
    return [{"path": str(d / "id_doc.jpg")}, {"path": str(d / "payslip.jpg")}]
