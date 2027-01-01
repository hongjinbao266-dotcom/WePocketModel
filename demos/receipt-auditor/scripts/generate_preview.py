from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "workbench-preview.png"
font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if not Path(font_path).exists():
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
try:
    title = ImageFont.truetype(font_path, 34)
    body = ImageFont.truetype(font_path, 19)
    small = ImageFont.truetype(font_path, 16)
except OSError:
    title = body = small = ImageFont.load_default()

canvas = Image.new("RGB", (1400, 900), "#f0f4f8")
draw = ImageDraw.Draw(canvas)
draw.text((42, 30), "WePM Receipt Auditor", fill="#102a43", font=title)
draw.text((44, 78), "Local multimodal extraction · hybrid retrieval · typed decision · evidence-first report", fill="#627d98", font=small)

cards = [
    ("receipt_01_meal.png", "REVIEW", "深圳湾咖啡店", "CNY 86.00", "Possible duplicate receipt", "#fff3bf", "#8d6b00"),
    ("receipt_04_office_over_limit.png", "REJECT", "南山办公用品", "CNY 688.00", "Amount exceeds office limit", "#ffe3e3", "#9b2c2c"),
    ("receipt_06_missing_date.png", "REVIEW", "深蓝打印店", "CNY 128.00", "Missing required date", "#fff3bf", "#8d6b00"),
]
for i, (name, status, merchant, total, reason, bg, fg) in enumerate(cards):
    x, y = 42, 140 + i * 235
    draw.rounded_rectangle((x, y, 1358, y + 205), radius=16, fill="white", outline="#d9e2ec", width=2)
    draw.rounded_rectangle((x + 20, y + 20, x + 190, y + 185), radius=8, fill="#f8fafc", outline="#bcccdc", width=1)
    draw.text((x + 32, y + 52), "RECEIPT", fill="#486581", font=body)
    draw.text((x + 32, y + 82), str(i + 1).zfill(2), fill="#243b53", font=title)
    draw.rounded_rectangle((x + 220, y + 20, x + 350, y + 52), radius=14, fill=bg)
    draw.text((x + 245, y + 27), status, fill=fg, font=small)
    draw.text((x + 220, y + 72), merchant, fill="#102a43", font=body)
    draw.text((x + 220, y + 108), total, fill="#334e68", font=body)
    draw.text((x + 220, y + 145), reason, fill=fg, font=small)
    draw.text((x + 865, y + 36), "Extracted fields", fill="#486581", font=small)
    draw.text((x + 865, y + 73), "merchant · date · amount · category", fill="#102a43", font=small)
    draw.text((x + 865, y + 112), "Evidence: source quote", fill="#627d98", font=small)
    draw.text((x + 865, y + 151), "Similar receipts · policy clauses", fill="#627d98", font=small)

canvas.save(OUT, optimize=True)
