import cv2
import numpy as np
import pytest

from conftest import HAS_TESSERACT
from data_gen.documents import id_lines, payslip_lines, render_id
from data_gen.noise import corrupt_line
from loanagents.textnorm import name_similarity, parse_date, parse_vnd, unaccent
from vision_service.extract import classify, extract
from vision_service.preprocess import estimate_skew, remove_colored_marks, rotate


def test_unaccent_preserves_length_and_maps_spans():
    s = "Họ và tên: NGUYỄN ĐỨC"
    assert unaccent(s) == "Ho va ten: NGUYEN DUC" and len(unaccent(s)) == len(s)


def test_number_and_date_parsing_with_ocr_confusions():
    assert parse_vnd("18.5OO.OOO") == 18_500_000
    assert parse_date("O7/O4/1992").isoformat() == "1992-04-07"
    assert parse_date("31/02/2000") is None


def test_name_similarity_ignores_diacritics():
    assert name_similarity("NGUYỄN THỊ HƯƠNG", "NGUYEN THI HUONG") == 1.0
    assert name_similarity("NGUYỄN THỊ HƯƠNG", "TRẦN VĂN NAM") < 0.6


def test_extract_id_from_clean_lines(applicant):
    person, _ = applicant
    ex = extract(id_lines(person))
    assert ex.doc_type == "id_doc" and not ex.missing
    assert ex.fields["so_giay_to"] == person.so_giay_to
    assert ex.fields["ho_ten"] == person.ho_ten
    assert ex.fields["ngay_sinh"] == person.ngay_sinh.isoformat()


def test_extract_payslip_and_cross_field_check(applicant):
    _, slip = applicant
    ex = extract(payslip_lines(slip))
    assert ex.doc_type == "payslip" and ex.fields["thuc_linh"] == slip.thuc_linh and not ex.warnings
    lines = [ln.replace("Phụ cấp:", "Phụ cấp: 9") if ln.startswith("Phụ cấp") else ln for ln in payslip_lines(slip)]
    assert any("không khớp" in w for w in extract(lines).warnings)


def test_zero_allowance_is_read():
    ex = extract(["PHIẾU LƯƠNG", "Họ và tên: AN", "Kỳ lương: tháng 11/2026", "Lương cơ bản: 9.000.000",
                  "Phụ cấp: 0", "Khấu trừ BHXH: 945.000", "Thực lĩnh: 8.055.000"])
    assert ex.fields["phu_cap"] == 0 and not ex.warnings


def test_extraction_survives_simulated_ocr_noise(applicant):
    person, _ = applicant
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(20):
        ex = extract([corrupt_line(ln, "medium", rng) for ln in id_lines(person)])
        ok += ex.fields.get("so_giay_to") == person.so_giay_to and ex.fields.get("ngay_sinh") == person.ngay_sinh.isoformat()
    assert ok >= 16


def test_classify_unknown():
    assert classify("Hóa đơn tiền điện tháng 11") == "unknown"
    assert extract(["xin chào"]).doc_type == "unknown"


@pytest.mark.parametrize("angle", [-5, -2, 0, 3, 6])
def test_deskew_recovers_rotation(applicant, angle):
    img, _, _ = render_id(applicant[0])
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    est = estimate_skew(rotate(gray, angle))
    assert abs(est + angle) < 0.5


def test_watermark_removal_keeps_text(applicant):
    img = cv2.cvtColor(np.array(render_id(applicant[0])[0]), cv2.COLOR_RGB2BGR)
    cleaned, frac = remove_colored_marks(img)
    assert 0.005 < frac < 0.2
    dark_before = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 80).sum()
    dark_after = (cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) < 80).sum()
    assert dark_after >= 0.95 * dark_before  # text strokes survive


@pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract not installed")
def test_real_ocr_on_clean_documents(doc_dir, applicant):
    from vision_service.ocr import TesseractBackend
    from vision_service.pipeline import process_image

    person, slip = applicant
    backend = TesseractBackend()
    ex, _, info = process_image((doc_dir / "id_doc.jpg").read_bytes(), backend)
    assert ex.fields["so_giay_to"] == person.so_giay_to and not ex.missing
    ex, _, _ = process_image((doc_dir / "payslip.jpg").read_bytes(), backend)
    assert ex.fields["thuc_linh"] == slip.thuc_linh
    assert info["marks_removed"] > 0
