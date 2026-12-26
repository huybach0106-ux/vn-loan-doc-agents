"""Write a small committed sample set (one eligible applicant, photo-like 'low' degradation)
for the README and the officer UI.   python -m data_gen.make_samples"""

from __future__ import annotations

import random

from loanagents.config import REPO_ROOT

from .build import make_payslip, make_person
from .documents import augment, render_id, render_payslip, save_document


def main() -> None:
    rng = random.Random(2026)
    out = REPO_ROOT / "data" / "samples"
    person = make_person(rng, age=34)
    slip = make_payslip(rng, person.ho_ten, (21_000_000, 21_000_001))
    for name, (img, lines, fields), dtype in [
        ("id_doc.jpg", render_id(person), "id_doc"),
        ("payslip.jpg", render_payslip(slip), "payslip"),
    ]:
        save_document(augment(img, "low", rng).resize((1050, int(img.height * 0.75))), lines, fields, dtype, out / name)
    print(f"samples -> {out}")


if __name__ == "__main__":
    main()
