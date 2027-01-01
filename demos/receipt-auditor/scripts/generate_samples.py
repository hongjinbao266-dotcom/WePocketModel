from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sample_receipts"
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
]


def font(size: int):
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    title_font, body_font = font(26), font(18)
    for item in manifest:
        image = Image.new("RGB", (900, 1200), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 35, 865, 1165), outline="#243b53", width=4)
        draw.text((70, 70), "LOCAL RECEIPT / DEMO DATA", fill="#243b53", font=title_font)
        draw.line((70, 125, 830, 125), fill="#829ab1", width=2)
        lines = [
            f"Merchant: {item['merchant']}",
            f"Date: {item['receipt_date'] or '—'}",
            f"Category: {item['category']}",
            f"Currency: {item['currency']}",
            f"Total: {item['amount']:.2f}",
            "",
            item["evidence"],
            "Synthetic sample for WePocketModel demo",
        ]
        y = 185
        for line in lines:
            draw.text((85, y), line, fill="#102a43", font=body_font)
            y += 58
        draw.rectangle((80, 720, 820, 1040), fill="#f0f4f8", outline="#bcccdc", width=2)
        draw.text((110, 765), "Evidence area", fill="#486581", font=title_font)
        draw.text((110, 830), "The auditor keeps the source image", fill="#627d98", font=body_font)
        draw.text((110, 875), "next to extracted fields and policy findings.", fill="#627d98", font=body_font)
        image.save(OUT / item["file"], format="PNG", optimize=True)


if __name__ == "__main__":
    main()
