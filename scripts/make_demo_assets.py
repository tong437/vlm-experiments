from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = ROOT / "data" / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

# chart-like image
img1 = Image.new("RGB", (640, 384), color=(250, 250, 245))
d1 = ImageDraw.Draw(img1)
d1.rectangle((50, 40, 590, 330), outline=(80, 80, 80), width=2)
points = [(70, 280), (150, 230), (230, 240), (310, 170), (390, 190), (470, 120), (560, 135)]
for i in range(len(points) - 1):
    d1.line((points[i], points[i + 1]), fill=(18, 102, 204), width=4)
for x, y in points:
    d1.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(18, 102, 204))
d1.text((55, 10), "Demo trend chart", fill=(30, 30, 30))
img1.save(ASSET_DIR / "demo_chart.png")

# photo-like abstract image
img2 = Image.new("RGB", (640, 384), color=(215, 236, 255))
d2 = ImageDraw.Draw(img2)
d2.rectangle((0, 250, 640, 384), fill=(120, 180, 110))
d2.ellipse((80, 70, 220, 210), fill=(255, 220, 90))
d2.polygon([(320, 260), (420, 120), (520, 260)], fill=(140, 120, 170))
d2.polygon([(240, 260), (320, 150), (390, 260)], fill=(90, 130, 180))
d2.text((20, 20), "Demo synthetic scene", fill=(30, 30, 30))
img2.save(ASSET_DIR / "demo_photo.png")

print(f"Saved demo assets to: {ASSET_DIR}")
