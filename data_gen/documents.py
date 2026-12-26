"""Render synthetic SPECIMEN documents (identity paper, payslip) with ground truth.

The layouts are deliberately generic and unlike any real government card: no emblem, no
official header, and a large "MẪU – DỮ LIỆU GIẢ LẬP" watermark on every image.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "C:/Windows/Fonts"]

SURNAMES = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Vũ", "Đặng", "Bùi", "Đỗ", "Ngô", "Dương", "Lý"]
MIDDLES = ["Văn", "Thị", "Minh", "Đức", "Thu", "Ngọc", "Quang", "Thanh", "Hữu", "Gia"]
GIVENS = ["An", "Bình", "Châu", "Dũng", "Giang", "Hà", "Hải", "Hương", "Khánh", "Lan", "Long", "Mai",
          "Nam", "Phúc", "Quân", "Sơn", "Thảo", "Trang", "Tuấn", "Việt", "Yến", "Huy", "Linh", "Đạt"]
EMPLOYERS = ["CÔNG TY TNHH DEMO SOFTWARE", "CÔNG TY CỔ PHẦN THỰC PHẨM MẪU", "CÔNG TY TNHH LOGISTICS GIẢ LẬP",
             "CÔNG TY CỔ PHẦN GIÁO DỤC DEMO", "CÔNG TY TNHH SẢN XUẤT MẪU"]


@dataclass
class Person:
    so_giay_to: str
    ho_ten: str
    ngay_sinh: date
    gioi_tinh: str
    quoc_tich: str
    co_gia_tri_den: date


@dataclass
class PayslipData:
    cong_ty: str
    ho_ten: str
    ky_luong: str  # YYYY-MM
    luong_co_ban: int
    phu_cap: int
    khau_tru: int

    @property
    def thuc_linh(self) -> int:
        return self.luong_co_ban + self.phu_cap - self.khau_tru


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in FONT_DIRS:
        p = Path(d) / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    raise FileNotFoundError("DejaVuSans not found: install fonts-dejavu (needed for Vietnamese glyphs)")


def random_name(rng: random.Random) -> str:
    return f"{rng.choice(SURNAMES)} {rng.choice(MIDDLES)} {rng.choice(GIVENS)}".upper()


def vnd(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _watermark(img: Image.Image) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = font(int(img.width * 0.07), bold=True)
    d.text((img.width * 0.12, img.height * 0.42), "MẪU – DỮ LIỆU GIẢ LẬP", font=f, fill=(200, 30, 30, 55))
    layer = layer.rotate(18, center=(img.width / 2, img.height / 2))
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def _render(header: str, lines: list[str], size=(1400, 900), bg=(246, 244, 238)) -> Image.Image:
    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, size[0] - 20, size[1] - 20], outline=(90, 90, 90), width=3)
    d.text((60, 50), header, font=font(40, bold=True), fill=(20, 40, 90))
    d.text((60, 105), "Tài liệu kiểm thử của Ngân hàng Demo – không có giá trị pháp lý", font=font(22), fill=(120, 60, 60))
    y = 180
    for line in lines:
        d.text((60, y), line, font=font(34), fill=(15, 15, 15))
        y += 62
    return _watermark(img)


def id_lines(p: Person) -> list[str]:
    return [
        f"Số giấy tờ: {p.so_giay_to}",
        f"Họ và tên: {p.ho_ten}",
        f"Ngày sinh: {p.ngay_sinh.strftime('%d/%m/%Y')}",
        f"Giới tính: {p.gioi_tinh}",
        f"Quốc tịch: {p.quoc_tich}",
        f"Có giá trị đến: {p.co_gia_tri_den.strftime('%d/%m/%Y')}",
    ]


def payslip_lines(s: PayslipData) -> list[str]:
    y, m = s.ky_luong.split("-")
    return [
        f"Công ty: {s.cong_ty}",
        f"Họ và tên: {s.ho_ten}",
        f"Kỳ lương: tháng {int(m):02d}/{y}",
        f"Lương cơ bản: {vnd(s.luong_co_ban)}",
        f"Phụ cấp: {vnd(s.phu_cap)}",
        f"Khấu trừ BHXH: {vnd(s.khau_tru)}",
        f"Thực lĩnh: {vnd(s.thuc_linh)}",
    ]


def augment(img: Image.Image, level: str, rng: random.Random) -> Image.Image:
    """Photo-like degradation: rotation, blur, sensor noise, JPEG artefacts, uneven light."""
    if level == "clean":
        return img
    strength = {"low": 1.0, "medium": 2.0, "high": 3.0}[level]
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    angle = rng.uniform(-1.5, 1.5) * strength
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    arr = cv2.warpAffine(arr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    k = 1 + 2 * int(strength)
    arr = cv2.GaussianBlur(arr, (k, k), 0)
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4 * strength, arr.shape)
    arr = np.clip(arr.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)
    gradient = np.tile(np.linspace(1.0, 1.0 - 0.08 * strength, w, dtype=np.float32), (h, 1))[..., None]
    arr = cv2.convertScaleAbs(arr * gradient)
    ok, enc = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, int(90 - 15 * strength)])
    arr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def save_document(img: Image.Image, lines: list[str], fields: dict, doc_type: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    gt = {"doc_type": doc_type, "lines": lines, "fields": fields}
    path.with_suffix(".gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return path


def render_id(p: Person) -> tuple[Image.Image, list[str], dict]:
    lines = id_lines(p)
    fields = {**asdict(p), "ngay_sinh": p.ngay_sinh.isoformat(), "co_gia_tri_den": p.co_gia_tri_den.isoformat()}
    return _render("GIẤY TỜ TÙY THÂN (MẪU)", lines), lines, fields


def render_payslip(s: PayslipData) -> tuple[Image.Image, list[str], dict]:
    lines = payslip_lines(s)
    fields = {**asdict(s), "thuc_linh": s.thuc_linh}
    return _render("PHIẾU LƯƠNG", lines, size=(1400, 950), bg=(255, 255, 255)), lines, fields
