"""Builds web/digit_templates.npz (the sudoku digits as printed in the newspaper) from the
examples in examples/sudoku, whose printed digits are listed in examples/sudoku/answers.json.

Run after adding examples:  .venv/bin/python tools/build_digit_templates.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nums import sudoku  # noqa: E402
from web import extract as letters_extract, render, sudoku_extract as sx  # noqa: E402

EXAMPLES = ROOT / "examples" / "sudoku"


def position(grid, size):
	W, H = size
	x0, y0, x1, y1 = grid.outline()
	return ("top" if (y0 + y1) / 2 < H / 2 else "bottom") + "-" + \
		("left" if (x0 + x1) / 2 < W / 2 else "right")


def samples():
	"""(digit, shape) for every printed digit in the examples."""
	answers = json.loads((EXAMPLES / "answers.json").read_text())
	for photo, truth in answers.items():
		image = letters_extract.prepare(render.load_photo((EXAMPLES / photo).read_bytes()))
		gray, blueness = sx.page_arrays(image)
		for grid in sx.find_grids(image):
			want = sudoku.parse("\n".join(truth[position(grid, image.size)]["givens"]))
			for cell, shape in sx.read_grid(gray, blueness, grid, with_shapes=True).items():
				if want[cell]:
					yield want[cell], shape


def main():
	by_digit: dict[int, list] = {}
	for digit, shape in samples():
		by_digit.setdefault(digit, []).append(shape)
	np.savez_compressed(sx.TEMPLATES_FILE, **{str(d): np.stack(s) for d, s in by_digit.items()})
	print({d: len(s) for d, s in sorted(by_digit.items())}, "->", sx.TEMPLATES_FILE)


if __name__ == "__main__":
	main()
