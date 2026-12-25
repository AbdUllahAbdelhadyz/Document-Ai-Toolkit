"""Optional real CPU inference on a synthetic ruled table."""

import numpy as np
from PIL import Image, ImageDraw

from src.engines import Engines
from src.schema import Config, Page
from src.text import recognize_table, tables


def main():
    c = Config(output_dir="runs/table_smoke", device="cpu")
    c.initialize()
    eng = Engines(c)
    img = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(img)
    for i in range(6):
        draw.line((50, 50 + i * 90, 750, 50 + i * 90), fill="black", width=3)
    for j in range(5):
        draw.line((50 + j * 175, 50, 50 + j * 175, 500), fill="black", width=3)
        if j < 4:
            for i in range(5):
                draw.text(
                    (63 + 175 * j, 66 + 90 * i),
                    f"Item {i * 4 + j}",
                    fill="black",
                    font_size=26,
                )
    a = np.asarray(img)
    p = Page(page_id="grid", filename="grid.png", width=800, height=600)
    p.tables = tables(a, p, c, eng)
    assert p.tables
    recognize_table(a, p.tables[0], p, eng)
    print("Table engine", eng.verified, "cell count", len(p.tables[0].cells))
    assert p.tables[0].cells and p.tables[0].structure


if __name__ == "__main__":
    main()
