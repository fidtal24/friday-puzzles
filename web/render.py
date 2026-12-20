"""Writes a solved puzzle's digits on an image, in a handwriting font.

Two modes:
* photo mode: a photo of the newspaper and the rectangle around the puzzle's letters. The letters
  are found in the photo and a digit is "hand written" next to each one.
* paper mode (no photo): the puzzle is drawn on a piece of paper and solved in handwriting.
"""
from __future__ import annotations

import io
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:  # iPhone photos (HEIC/HEIF)
	from pillow_heif import register_heif_opener
	register_heif_opener()
except ImportError:
	pass

from nums import puzzle_solver

FONTS = Path(__file__).parent / "fonts"
HAND_FONT = FONTS / "Caveat.ttf"
HAND_HEBREW_FONT = FONTS / "AmaticSC-Bold.ttf"
PRINT_FONT = FONTS / "NotoSansHebrew.ttf"

INKS = {
	"blue": (28, 52, 150),
	"black": (25, 25, 30),
	"red": (190, 30, 35),
	"green": (20, 110, 60),
}

UNDERLINE = re.compile(r"\x1b\[4m(.*?)\x1b\[0m")


# --------------------------------------------------------------------------------------------
# Layout: which digit sits in which row / column of the puzzle
# --------------------------------------------------------------------------------------------
@dataclass
class Cell:
	row: int
	col: int
	letter: str
	digit: str


@dataclass
class Layout:
	cells: list[Cell]
	rows: int
	cols: int
	underlines: list[tuple[int, int, int]]  # (row, first col, last col) - drawn under the row
	missing: Optional[int]
	name: str
	solution: list[str]

	def row_cells(self, row: int) -> list[Cell]:
		return sorted((c for c in self.cells if c.row == row), key=lambda c: c.col)


def solve_layout(words: list[str]) -> Layout:
	solver = puzzle_solver.PuzzleSolver(words)
	solver.solve()
	puzzle = solver.puzzle
	if not puzzle.solution:
		raise ValueError("No solution found - please check the letters.")

	letter_lines = puzzle.add_spaces(list(puzzle.words))
	digit_lines = puzzle.add_spaces(list(puzzle.solution))
	underlined = puzzle.add_underscore(puzzle.add_spaces(list(puzzle.words)))

	cells = []
	for row, (letters, digits) in enumerate(zip(letter_lines, digit_lines)):
		for col, (letter, digit) in enumerate(zip(letters, digits)):
			if letter not in " |":
				cells.append(Cell(row, col, letter, digit))

	underlines = []
	for row, line in enumerate(underlined):
		col = 0
		for part in re.split(r"(\x1b\[4m.*?\x1b\[0m)", line):
			match = UNDERLINE.fullmatch(part)
			text = match.group(1) if match else part
			if match and text:
				underlines.append((row, col, col + len(text) - 1))
			col += len(text)

	return Layout(
		cells=cells,
		rows=len(letter_lines),
		cols=max(len(line) for line in letter_lines),
		underlines=underlines,
		missing=puzzle.missing_num,
		name=puzzle.name,
		solution=list(puzzle.solution),
	)


# --------------------------------------------------------------------------------------------
# Handwriting
# --------------------------------------------------------------------------------------------
class Pen:
	"""Draws short strings so they look hand written: jitter in size, angle and position."""

	def __init__(self, color=INKS["blue"], seed: Optional[int] = None):
		self.color = color
		self.rng = random.Random(seed)
		self._fonts: dict = {}

	def font(self, path: Path, size: int):
		key = (path, size)
		if key not in self._fonts:
			font = ImageFont.truetype(str(path), size)
			if path == HAND_FONT:
				try:
					font.set_variation_by_axes([560])  # a little heavier than regular: a pen
				except Exception:
					pass
			self._fonts[key] = font
		return self._fonts[key]

	def write(self, image: Image.Image, text: str, point: tuple[float, float], height: float,
			  font_path: Path = HAND_FONT, jitter: bool = True, anchor: str = "center"):
		"""Writes `text` so that its digits are about `height` pixels tall.

		anchor "center": the ink is centered on `point`.
		anchor "left-bottom": the ink's bottom-left corner is at `point`."""
		rng = self.rng
		# Small variations only: a hand is not a printer, but the digits must stay in place.
		scale = rng.uniform(0.95, 1.05) if jitter else 1.0
		angle = rng.uniform(-4, 4) if jitter else 0.0
		dx = rng.uniform(-0.03, 0.03) * height if jitter else 0.0
		dy = rng.uniform(-0.03, 0.03) * height if jitter else 0.0

		# Caveat's digits are ~0.62 of the font size.
		size = max(8, int(height * scale / 0.62))
		font = self.font(font_path, size)
		left, top, right, bottom = font.getbbox(text)
		pad = size // 3
		tile = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
		ImageDraw.Draw(tile).text((pad - left, pad - top), text, font=font, fill=235)
		tile = tile.rotate(angle, resample=Image.BICUBIC, expand=True)

		ink = Image.new("RGBA", tile.size, self.color + (0,))
		ink.putalpha(tile)
		ink_box = tile.getbbox() or (0, 0, tile.width, tile.height)
		if anchor == "right-bottom":
			x = int(point[0] + dx - ink_box[2])
			y = int(point[1] + dy - ink_box[3])
		elif anchor == "left-bottom":
			x = int(point[0] + dx - ink_box[0])
			y = int(point[1] + dy - ink_box[3])
		else:
			x = int(point[0] + dx - (ink_box[0] + ink_box[2]) / 2)
			y = int(point[1] + dy - (ink_box[1] + ink_box[3]) / 2)
		image.alpha_composite(ink, (x, y)) if image.mode == "RGBA" else image.paste(ink, (x, y), ink)

	def write_hebrew(self, image, text, center, height):
		# Pillow without libraqm draws left to right: reverse Hebrew runs by hand.
		visual = "".join(reversed(text))
		self.write(image, visual, center, height * 1.4, font_path=HAND_HEBREW_FONT)


def missing_text(missing: int) -> str:
	return f"הספרה {missing} לא משתתפת"


# --------------------------------------------------------------------------------------------
# Paper mode
# --------------------------------------------------------------------------------------------
def render_paper(layout: Layout, ink: str = "blue", seed: Optional[int] = None) -> Image.Image:
	cell_w, cell_h = 70, 130
	margin_x, margin_top = 70, 70
	width = margin_x * 2 + cell_w * layout.cols
	height = margin_top + cell_h * layout.rows + 130

	image = Image.new("RGBA", (width, height), (250, 248, 240, 255))
	draw = ImageDraw.Draw(image)
	letter_font = ImageFont.truetype(str(PRINT_FONT), 46)
	pen = Pen(INKS.get(ink, INKS["blue"]), seed)

	def cell_center(row, col):
		return margin_x + col * cell_w + cell_w / 2, margin_top + row * cell_h + cell_h * 0.68

	for cell in layout.cells:
		cx, cy = cell_center(cell.row, cell.col)
		draw.text((cx, cy), cell.letter, font=letter_font, fill=(30, 30, 30), anchor="mm")

	for row, first, last in layout.underlines:
		_, cy = cell_center(row, first)
		y = cy + 36
		draw.line([(margin_x + first * cell_w + 6, y), (margin_x + (last + 1) * cell_w - 6, y)],
				  fill=(30, 30, 30), width=3)

	for cell in layout.cells:
		cx, cy = cell_center(cell.row, cell.col)
		pen.write(image, cell.digit, (cx, cy - 58), 34)

	if layout.missing is not None:
		pen.write_hebrew(image, missing_text(layout.missing), (width / 2, height - 70), 34)

	return image.convert("RGB")


# --------------------------------------------------------------------------------------------
# Photo mode
# --------------------------------------------------------------------------------------------
@dataclass
class Box:
	x0: float
	y0: float
	x1: float
	y1: float

	@property
	def cx(self):
		return (self.x0 + self.x1) / 2

	@property
	def h(self):
		return self.y1 - self.y0


def ink_mask(gray: np.ndarray) -> np.ndarray:
	"""Dark pixels (letters, lines) as a bool mask, using Otsu's threshold."""
	hist = np.bincount(gray.ravel(), minlength=256).astype(float)
	total = gray.size
	sum_all = np.dot(np.arange(256), hist)
	weight_b = sum_b = 0.0
	best, threshold = -1.0, 128
	for t in range(256):
		weight_b += hist[t]
		if weight_b == 0 or weight_b == total:
			continue
		sum_b += t * hist[t]
		mean_b = sum_b / weight_b
		mean_f = (sum_all - sum_b) / (total - weight_b)
		between = weight_b * (total - weight_b) * (mean_b - mean_f) ** 2
		if between > best:
			best, threshold = between, t
	return gray <= threshold


def remove_lines(mask: np.ndarray) -> np.ndarray:
	"""Erases the long horizontal rules under the numbers, so they don't join rows together."""
	mask = mask.copy()
	width = mask.shape[1]
	for y in range(mask.shape[0]):
		row = mask[y]
		if row.sum() < width * 0.25:
			continue
		# longest run of ink in this pixel row
		padded = np.concatenate(([0], row.view(np.int8), [0]))
		edges = np.flatnonzero(np.diff(padded))
		runs = edges[1::2] - edges[::2]
		if runs.size and runs.max() > width * 0.3:
			mask[y] = False
	return mask


def segments(profile: np.ndarray, min_value: float = 0.5) -> list[tuple[int, int]]:
	"""[start, end) ranges where profile > min_value."""
	on = np.concatenate(([0], (profile > min_value).view(np.int8), [0]))
	edges = np.flatnonzero(np.diff(on))
	return list(zip(edges[::2], edges[1::2]))


def merge_to_count(spans: list[tuple[int, int]], count: int) -> Optional[list[tuple[int, int]]]:
	"""Merges the closest neighbours until there are `count` spans (letters made of 2 strokes,
	like ה or ק, come out as 2 spans)."""
	spans = list(spans)
	if len(spans) < count:
		return None
	while len(spans) > count:
		gaps = [spans[k + 1][0] - spans[k][1] for k in range(len(spans) - 1)]
		k = int(np.argmin(gaps))
		spans[k:k + 2] = [(spans[k][0], spans[k + 1][1])]
	return spans


def find_rows(mask: np.ndarray, expected: int) -> list[tuple[int, int]]:
	profile = mask.sum(axis=1)
	rows = segments(profile, max(1.0, mask.shape[1] * 0.004))
	rows = [r for r in rows if r[1] - r[0] >= 3]

	if rows:
		# merge pieces of the same row (dots, the gap inside a letter)
		median = float(np.median([b - a for a, b in rows]))
		merged = [rows[0]]
		for a, b in rows[1:]:
			if a - merged[-1][1] < median * 0.25:
				merged[-1] = (merged[-1][0], b)
			else:
				merged.append((a, b))
		rows = merged

	if len(rows) > expected:
		rows = merge_to_count(rows, expected)
	if not rows or len(rows) != expected:
		# fall back to equal rows
		step = mask.shape[0] / expected
		rows = [(int(k * step + step * 0.15), int((k + 1) * step - step * 0.15))
				for k in range(expected)]
	return rows


def locate_letters(gray: np.ndarray, layout: Layout) -> dict[tuple[int, int], Box]:
	"""Box (in crop coordinates) of every letter of the layout."""
	mask = remove_lines(ink_mask(gray))
	rows = find_rows(mask, layout.rows)
	boxes: dict[tuple[int, int], Box] = {}
	fit_points = []

	unmatched = []
	for row, (y0, y1) in enumerate(rows):
		cells = layout.row_cells(row)
		if not cells:
			continue
		band = mask[y0:y1]
		spans = segments(band.sum(axis=0), 0.5)
		spans = [s for s in spans if s[1] - s[0] >= 2]
		spans = merge_to_count(spans, len(cells))
		if spans is None:
			unmatched.append(row)
			continue
		for cell, (x0, x1) in zip(cells, spans):
			ys = np.flatnonzero(band[:, x0:x1].any(axis=1))
			top, bottom = (y0 + ys[0], y0 + ys[-1] + 1) if ys.size else (y0, y1)
			boxes[(cell.row, cell.col)] = Box(x0, top, x1, bottom)
			fit_points.append((cell.col, (x0 + x1) / 2))

	if unmatched:
		# Letters are on a regular grid: x = a + b * column, fitted on the rows that worked.
		cols = np.array([p[0] for p in fit_points], dtype=float)
		xs = np.array([p[1] for p in fit_points], dtype=float)
		if len(set(cols)) >= 2:
			b, a = np.polyfit(cols, xs, 1)
		else:
			b = gray.shape[1] / max(layout.cols, 1)
			a = b / 2
		for row in unmatched:
			y0, y1 = rows[row]
			for cell in layout.row_cells(row):
				cx = a + b * cell.col
				boxes[(cell.row, cell.col)] = Box(cx - b * 0.35, y0, cx + b * 0.35, y1)

	return boxes


def load_photo(data: bytes) -> Image.Image:
	image = Image.open(io.BytesIO(data))
	image = ImageOps.exif_transpose(image)  # phone photos are often stored rotated
	return image.convert("RGBA")


def render_photo(photo: Image.Image, crop: tuple[float, float, float, float], layout: Layout,
				 ink: str = "blue", position: str = "corner", seed: Optional[int] = None,
				 ) -> Image.Image:
	"""crop: (x0, y0, x1, y1) of the puzzle's letters, in photo pixels."""
	x0, y0, x1, y1 = (int(round(v)) for v in crop)
	x0, x1 = sorted((max(0, x0), min(photo.width, x1)))
	y0, y1 = sorted((max(0, y0), min(photo.height, y1)))
	if x1 - x0 < 10 or y1 - y0 < 10:
		raise ValueError("The marked area is too small.")

	# Find the letters in the original pixels...
	gray = np.asarray(photo.crop((x0, y0, x1, y1)).convert("L"))
	boxes = locate_letters(gray, layout)

	# ...but write on an enlarged copy of small photos, so the handwriting has pixels to work with.
	image = photo.copy()
	factor = 1600 / max(image.size)
	if factor > 1:
		image = image.resize((round(image.width * factor), round(image.height * factor)),
							 Image.LANCZOS)
		x0, y0, x1, y1 = (v * factor for v in (x0, y0, x1, y1))
		boxes = {k: Box(b.x0 * factor, b.y0 * factor, b.x1 * factor, b.y1 * factor)
				 for k, b in boxes.items()}
	pen = Pen(INKS.get(ink, INKS["blue"]), seed)

	# Size by the tall letters (י is tiny), and align every row's digits on one line.
	heights = sorted(b.h for b in boxes.values())
	letter_h = heights[int(len(heights) * 0.8)] if heights else (y1 - y0) / layout.rows
	row_top: dict[int, float] = {}
	for (row, _), b in boxes.items():
		row_top[row] = min(row_top.get(row, b.y0), b.y0)

	writes = []  # (text, point, size, hebrew, anchor)
	for cell in layout.cells:
		box = boxes.get((cell.row, cell.col))
		if box is None:
			continue
		top = row_top[cell.row]
		if position == "on":
			# straight over the letter (the letter stays visible under the ink)
			writes.append((cell.digit, (x0 + box.cx, y0 + top + letter_h / 2), letter_h, False,
						   "center"))
		elif position == "above":
			# centered above the letter
			writes.append((cell.digit, (x0 + box.cx, y0 + top - letter_h * 0.5), letter_h * 0.75,
						   False, "center"))
		else:
			# "corner" (default): above the letter, starting at its left edge. Every digit of a
			# row sits on the same line, just above the row's tallest letter.
			writes.append((cell.digit, (x0 + box.x0, y0 + top - letter_h * 0.12),
						   letter_h * 0.6, False, "left-bottom"))

	if layout.missing is not None:
		bottom = max((y0 + b.y1 for b in boxes.values()), default=y1)
		label_h = letter_h * 0.7
		writes.append((missing_text(layout.missing), ((x0 + x1) / 2, bottom + label_h * 1.3),
					   label_h, True, "center"))

	# Make room on the canvas if the writing goes past the photo's edges.
	need_top = max(0, int(-min(c[1] - 1.2 * sz for _, c, sz, _, _ in writes)))
	need_bottom = max(0, int(max(c[1] + sz for _, c, sz, _, _ in writes) - image.height))
	if need_top or need_bottom:
		paper = tuple(int(v) for v in np.median(np.asarray(image.convert("RGB")).reshape(-1, 3),
												 axis=0)) + (255,)
		grown = Image.new("RGBA", (image.width, image.height + need_top + need_bottom), paper)
		grown.paste(image, (0, need_top))
		image = grown

	boxes = [(x0, y0 + need_top, x1, y1 + need_top)]
	for text, (px, py), size, hebrew, anchor in writes:
		if hebrew:
			pen.write_hebrew(image, text, (px, py + need_top), size)
			half = 0.3 * size * len(text)
			boxes.append((px - half, py + need_top - size, px + half, py + need_top + size))
		else:
			pen.write(image, text, (px, py + need_top), size, anchor=anchor)
			boxes.append((px - size, py + need_top - size, px + size, py + need_top + size))

	# keep only the marked puzzle (a newspaper photo often holds other puzzles too)
	image = crop_around(image, boxes, margin=1.2 * letter_h)
	return image.convert("RGB")


def to_png(image: Image.Image) -> bytes:
	buffer = io.BytesIO()
	image.save(buffer, format="PNG", optimize=True)
	return buffer.getvalue()


def to_jpeg(image: Image.Image) -> bytes:
	buffer = io.BytesIO()
	image.save(buffer, format="JPEG", quality=90)
	return buffer.getvalue()


def debug_boxes(photo: Image.Image, crop, layout: Layout) -> Image.Image:
	"""The found letter boxes, for tuning the detection."""
	x0, y0, x1, y1 = (int(v) for v in crop)
	gray = np.asarray(photo.crop((x0, y0, x1, y1)).convert("L"))
	image = photo.convert("RGB").copy()
	draw = ImageDraw.Draw(image)
	draw.rectangle((x0, y0, x1, y1), outline=(0, 160, 0))
	for (row, col), b in locate_letters(gray, layout).items():
		draw.rectangle((x0 + b.x0, y0 + b.y0, x0 + b.x1, y0 + b.y1), outline=(220, 0, 0))
	return image


# --------------------------------------------------------------------------------------------
# Photo mode, with the symbols found automatically (web/extract.py)
# --------------------------------------------------------------------------------------------
def crop_around(image: Image.Image, boxes, margin: float) -> Image.Image:
	"""The part of the image holding all the boxes (x0, y0, x1, y1), plus a margin."""
	x0 = max(0, int(min(b[0] for b in boxes) - margin))
	y0 = max(0, int(min(b[1] for b in boxes) - margin))
	x1 = min(image.width, int(max(b[2] for b in boxes) + margin))
	y1 = min(image.height, int(max(b[3] for b in boxes) + margin))
	return image.crop((x0, y0, x1, y1))


def clear_of_bracket(corner, size, glyph, bracket):
	"""A digit (bottom-right `corner`, `size` tall) that would touch the division's bracket
	bar moves just right of the bar, and up above its symbol if it would cover it there."""
	if not bracket:
		return corner
	bx, by, bw, bh = bracket
	x, y = corner
	width, gap = 0.6 * size, 0.4 * size
	touches = x - width < bx + bw + gap and x > bx - gap and y > by and y - size < by + bh
	if not touches:
		return corner
	x = bx + bw + gap + width
	if x > glyph.x0 and y > glyph.y0:  # now over the symbol: write it above the symbol
		y = glyph.y0 - 0.08 * size
	return x, y


def render_extraction(photo: Image.Image, extraction, solution: list[str], missing: Optional[int],
					  ink: str = "black", seed: Optional[int] = None) -> Image.Image:
	"""Writes every digit the way it is done by hand: small, above and to the left of its
	symbol, and the missing digit in a sentence under the puzzle."""
	glyphs = extraction.all_glyphs()
	tall = [g.h for g in glyphs if not g.is_dash()] or [g.h for g in glyphs]
	letter_h = float(np.median(tall))
	letter_w = float(np.median([g.w for g in glyphs if not g.is_dash()] or [letter_h]))

	row_cy: dict[int, list[float]] = {}
	for g in glyphs:
		row_cy.setdefault(g.row, []).append(g.cy)
	row_cy = {row: float(np.median(v)) for row, v in row_cy.items()}

	writes = []
	for word, number in zip(extraction.glyphs, solution):
		if len(word) != len(number):
			raise ValueError("The solution doesn't match the symbols found in the photo.")
		for g, digit in zip(word, number):
			# bottom-right corner of the digit: just left of the symbol's left edge, a little
			# above the middle of the row (so above a dash, beside the top half of a letter)
			size = letter_h * 0.62
			corner = (g.x0 + 0.12 * min(g.w, letter_w), row_cy[g.row] - 0.18 * letter_h)
			corner = clear_of_bracket(corner, size, g, extraction.bracket)
			writes.append((digit, corner, size, "right-bottom"))

	image = (extraction.image or photo).convert("RGBA")
	pen = Pen(INKS.get(ink, INKS["black"]), seed)
	for text, point, size, anchor in writes:
		pen.write(image, text, point, size, anchor=anchor)

	if missing is not None:
		bottom = max(g.y1 for g in glyphs)
		left = min(g.x0 for g in glyphs)
		right = max(g.x1 for g in glyphs)
		label_h = letter_h * 0.9
		y = bottom + label_h * 1.6
		if y + label_h > image.height:
			grown = Image.new("RGBA", (image.width, int(y + label_h * 1.5)),
							  tuple(int(v) for v in np.median(
								  np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0)) + (255,))
			grown.paste(image, (0, 0))
			image = grown
		pen.write_hebrew(image, missing_text(missing), ((left + right) / 2, y), label_h)

	# keep only the puzzle (a newspaper photo often holds other puzzles too)
	boxes = [(g.x0, g.y0, g.x1, g.y1) for g in glyphs]
	boxes += [(x, y, x + w, y + h) for x, y, w, h in extraction.rules]
	boxes += [(px - size, py - size, px, py) for _, (px, py), size, _ in writes]
	if missing is not None:
		half = 0.3 * label_h * len(missing_text(missing))
		boxes.append(((left + right) / 2 - half, y - label_h, (left + right) / 2 + half, y + label_h))
	image = crop_around(image, boxes, margin=1.2 * letter_h)
	return image.convert("RGB")


# --------------------------------------------------------------------------------------------
# Sudoku: the missing digits written into the empty cells, on the page itself
# --------------------------------------------------------------------------------------------
def render_sudoku(photo: Image.Image, grids, ink: str = "black",
				  seed: Optional[int] = None) -> Image.Image:
	"""Every empty cell gets its digit, hand written in the middle of the cell. The page is
	cropped to the sudokus (with their titles)."""
	image = photo.convert("RGBA")
	pen = Pen(INKS.get(ink, INKS["black"]), seed)
	for grid in grids:
		for cell in range(81):
			if grid.givens[cell]:
				continue
			size = grid.cell_size(cell)
			pen.write(image, str(grid.solution[cell]), grid.cell_center(cell), 0.5 * size)

	outlines = [grid.outline() for grid in grids]
	size = float(np.median([o[3] - o[1] for o in outlines]))
	boxes = [(x0, y0 - 0.1 * size, x1, y1) for x0, y0, x1, y1 in outlines]  # titles above
	image = crop_around(image, boxes, margin=0.03 * size)
	return image.convert("RGB")


CURSIVE_HEBREW_FONT = FONTS / "KtavYadCLM-MediumItalic.otf"


def render_crossword(photo: Image.Image, grid, rows: list[str], ink: str = "blue",
					 seed: Optional[int] = None) -> Image.Image:
	"""Writes each solved letter in the middle of its cell, in Hebrew cursive (regular forms
	only, as the user writes). `grid` is a crossword.extract.Grid; `rows` the solved rows (right
	to left, '#' black, '.' left empty)."""
	image = ImageOps.exif_transpose(photo).convert("RGBA")
	pen = Pen(INKS.get(ink, INKS["blue"]), seed)
	for r, row in enumerate(rows):
		for c, letter in enumerate(row):
			if letter in "#.":
				continue
			x, y = grid.cell_center(r, c)
			side = grid.side
			# a little below and left of the middle: the cell's number is in its top-right corner
			point = (x - 0.05 * side, y + 0.06 * side)
			pen.write(image, letter, point, 0.42 * side, font_path=CURSIVE_HEBREW_FONT)
	return image.convert("RGB")
