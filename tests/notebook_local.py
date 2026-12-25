"""Execute the actual notebook code sequentially outside Colab. Uses data_sample."""

import sys
from pathlib import Path

import nbformat
from PIL import Image


def run():
    nb = nbformat.read("Historical_Document_AI_Colab.ipynb", as_version=4)
    nbformat.validate(nb)
    displays = []

    def display(im):
        if isinstance(im, Image.Image):
            displays.append(im.size)

    scope = {"display": display, "__name__": "__main__"}
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            print("Executing", i, flush=True)
            exec(compile(cell.source, f"cell {i}", "exec"), scope)
            if "COLAB" in scope:
                assert not scope["COLAB"]
    for name, data in scope["sources"].items():
        assert Path(name).read_text(encoding="utf8") == data, name
    print("validated notebook, gallery sizes", displays, sys.version)
    assert displays


if __name__ == "__main__":
    run()
