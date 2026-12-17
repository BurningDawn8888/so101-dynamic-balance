#!/usr/bin/env python3
"""Create a true-scale A4 sheet of four 20 mm ArUco markers."""
from io import BytesIO
from pathlib import Path

import cv2
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "so101_aruco_20mm_A4.pdf"
MARKER_MM = 20.0       # black marker outer edge, measured after printing
CARD_MM = 30.0         # white backing/quiet-zone cut square
IDS = (0, 1, 2, 3)


def marker_reader(marker_id: int):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    pixels = cv2.aruco.generateImageMarker(dictionary, marker_id, 800, borderBits=1)
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUT), pagesize=A4, pageCompression=0)
    width, height = A4
    c.setTitle("SO-101 ArUco 20 mm print sheet")
    c.setFont("Helvetica-Bold", 16)
    c.drawString(18 * mm, height - 20 * mm, "SO-101 ArUco markers - true scale")
    c.setFont("Helvetica", 10)
    c.drawString(18 * mm, height - 27 * mm, "Dictionary: DICT_4X4_50 | IDs: 0, 1, 2, 3")
    c.drawString(18 * mm, height - 33 * mm, "Print at Actual size / 100%. Disable Fit, Scale or Shrink oversized pages.")
    c.drawString(18 * mm, height - 39 * mm, "Black marker edge must measure exactly 20 mm after printing.")

    positions = [(42, 190), (118, 190), (42, 105), (118, 105)]
    for marker_id, (x_mm, y_mm) in zip(IDS, positions):
        # 30 mm white backing; the 20 mm marker is centered, leaving 5 mm quiet zone.
        c.setFillColorRGB(1, 1, 1)
        c.setStrokeColorRGB(0.7, 0.7, 0.7)
        c.rect(x_mm * mm, y_mm * mm, CARD_MM * mm, CARD_MM * mm, fill=1, stroke=1)
        inset = (CARD_MM - MARKER_MM) / 2.0
        c.drawImage(marker_reader(marker_id), (x_mm + inset) * mm, (y_mm + inset) * mm,
                    MARKER_MM * mm, MARKER_MM * mm, preserveAspectRatio=True, mask=None)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString((x_mm + CARD_MM / 2) * mm, (y_mm - 6) * mm, f"M{marker_id} / ID {marker_id}")
        c.setFont("Helvetica", 8)
        c.drawCentredString((x_mm + CARD_MM / 2) * mm, (y_mm - 10) * mm,
                            "cut white card: 30 x 30 mm")

    # A physical ruler makes incorrect printer scaling immediately visible.
    x0, y0 = 45 * mm, 55 * mm
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(1)
    c.line(x0, y0, x0 + 50 * mm, y0)
    for i in range(0, 51, 5):
        tick = 5 * mm if i % 10 == 0 else 3 * mm
        c.line(x0 + i * mm, y0 - tick / 2, x0 + i * mm, y0 + tick / 2)
        if i % 10 == 0:
            c.setFont("Helvetica", 8)
            c.drawCentredString(x0 + i * mm, y0 - 7 * mm, str(i))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x0, y0 + 8 * mm, "Verification ruler: 50 mm")
    c.setFont("Helvetica", 9)
    c.drawString(18 * mm, 28 * mm, "Mount all four markers face-up on tabs fixed to the moving tray.")
    c.drawString(18 * mm, 22 * mm, "Do not crop the 5 mm white quiet zone around the black marker.")
    c.save()
    print(OUT)


if __name__ == "__main__":
    main()
