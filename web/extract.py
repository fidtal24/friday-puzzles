"""Reads the puzzle from a newspaper photo: where every symbol is and which word it belongs to.

The solver never needs to know *which* Hebrew letter a symbol is, only which symbols are the
same letter. So instead of OCR, the symbols are grouped by how they look (the newspaper prints
every letter in one font): a letter puzzle always has 9 different letters, an x puzzle has 'x'
and '-'. A grouping is accepted only if the puzzle it gives has exactly one solution.

Finding the puzzle on the page:
  1. dark, colourless ink only (drops the red title, the blue badge, the paper's grid);
  2. the long horizontal rules under the numbers anchor the puzzle; division also has the
     "L" shaped bracket around the divisor;
  3. symbols are grouped into rows; rows are taken around the rules for as long as they look
     like puzzle rows (few, widely spaced symbols), which stops at the paragraph above.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nums import puzzle_solver

HEBREW = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ"


@dataclass
class Glyph:
	x0: int
	y0: int
	x1: int
	y1: int
	row: int = -1
	label: int = -1

	@property
	def w(self):
		return self.x1 - self.x0

	@property
	def h(self):
		return self.y1 - self.y0

	@property
	def cx(self):
		return (self.x0 + self.x1) / 2

	@property
	def cy(self):
		return (self.y0 + self.y1) / 2

	dash: Optional[bool] = None  # set when the puzzle is known to be an x puzzle

	def is_dash(self):
		if self.dash is not None:
			return self.dash
		return self.w > 1.8 * self.h


@dataclass
class Extraction:
	words: list[str]  # in the solver's order (Hebrew words in reading order, right to left)
	glyphs: list[list[Glyph]]  # per word, left to right on the page
	is_x: bool
	is_division: bool
	rules: list[tuple[int, int, int, int]] = field(default_factory=list)
	gray: Optional[np.ndarray] = None
	# the photo the symbols were found on (straightened if the photo was tilted): write on it
	image: Optional[Image.Image] = None
	# a division's bracket bar (x, y, w, h): nothing should be written over it
	bracket: Optional[tuple[int, int, int, int]] = None

	def all_glyphs(self):
		return [g for word in self.glyphs for g in word]


class ExtractionError(ValueError):
	pass


# --------------------------------------------------------------------------------------------
# Page analysis
# --------------------------------------------------------------------------------------------
def ink_mask(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""(mask of the ink, how much darker than its paper every pixel is)."""
	gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
	# The paper's brightness everywhere (closing erases strokes thinner than the kernel), so
	# shadows and uneven light don't matter: ink is what is clearly darker than its paper.
	k = max(15, (min(gray.shape) // 30) | 1)
	background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
								  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
	darker = cv2.subtract(background, gray)
	otsu, _ = cv2.threshold(darker, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
	# Phone sharpening makes stroke edges darker than their middle: a lower threshold, then
	# close small gaps, keep the strokes solid.
	mask = (darker > max(0.5 * otsu, 18)).astype(np.uint8) * 255
	mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

	# printed ink is black/grey: drop coloured areas (title bar, badges, coloured photos)
	# (HSV saturation is high for any dark pixel, so use the plain colour spread instead)
	spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2)
	mask[spread > 55] = 0

	return mask, darker


def components(mask: np.ndarray):
	n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
	return labels, [tuple(int(v) for v in stats[k]) + (k,) for k in range(1, n)]


def find_bracket(labels, comp, thickness) -> Optional[int]:
	"""x of the division bracket's vertical bar, if this component is the "L" bracket."""
	x, y, w, h, area, k = comp
	if h < 3 * thickness:
		return None
	piece = labels[y:y + h, x:x + w] == k
	cols = piece.sum(axis=0)
	best = int(np.argmax(cols))
	if cols[best] > 0.6 * h and piece[-max(2, thickness):, :].any(axis=0).mean() > 0.6:
		return x + best
	return None


STANDARD_SIZE = 1600


def prepare(image: Image.Image) -> Image.Image:
	"""Every photo is brought to the same size first, so a letter is about as many pixels
	tall whatever the phone or the zoom was."""
	factor = STANDARD_SIZE / max(image.size)
	if abs(factor - 1) > 0.02:
		image = image.resize((round(image.width * factor), round(image.height * factor)),
							 Image.LANCZOS)
	return image


def skew_angle(image: Image.Image) -> float:
	"""How many degrees the puzzle's lines are tilted (from the longest horizontal lines)."""
	rgb = np.asarray(image.convert("RGB"))
	H, W = rgb.shape[:2]
	mask, _ = ink_mask(rgb)
	# a shorter kernel than for finding rules, so tilted lines survive too
	horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(20, int(0.04 * W))), np.uint8))
	labels, comps = components(horizontal)
	lines = sorted((c for c in comps if c[2] > 0.12 * W and c[3] < 0.08 * H), key=lambda c: -c[2])
	angles, weights = [], []
	for x, y, w, h, _, k in lines[:4]:
		ys, xs = np.nonzero(labels[y:y + h, x:x + w] == k)
		if len(xs) < 20:
			continue
		slope = np.polyfit(xs, ys, 1)[0]
		angles.append(np.degrees(np.arctan(slope)))
		weights.append(w)
	return float(np.average(angles, weights=weights)) if angles else 0.0


def extract(image: Image.Image, keep_gray: bool = False) -> Extraction:
	"""Finds the puzzle in the photo. A tilted photo is straightened first."""
	original = image.convert("RGB")
	paper = tuple(int(v) for v in np.median(np.asarray(original).reshape(-1, 3), axis=0))
	total = 0.0
	for _ in range(3):  # other lines on the page can pull the estimate: repeat until level
		angle = skew_angle(image)
		if abs(angle) <= 0.25:
			break
		total += angle
		# always rotate the original once (no blur from rotating twice)
		image = original.rotate(total, resample=Image.BICUBIC, fillcolor=paper)
	found = _extract(image, keep_gray)
	found.image = image
	return found


def _extract(image: Image.Image, keep_gray: bool = False) -> Extraction:
	rgb = np.asarray(image.convert("RGB"))
	H, W = rgb.shape[:2]
	global _coverage_mask
	mask, darker = ink_mask(rgb)

	# 1. rules: what survives an opening with a long horizontal kernel is a long horizontal
	#    line, even where a letter touches it.
	long = max(30, int(0.08 * W))
	horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, long), np.uint8))
	line_labels, line_comps = components(horizontal)
	candidates = [c for c in line_comps if c[2] > 0.12 * W and c[3] < 0.05 * H]
	if not candidates:
		raise ExtractionError("Couldn't find the puzzle's lines in the photo.")
	# The puzzle's lines are printed alike: as thick as the longest one (not a hairline under
	# some text) and in the same black ink (not a line inside a coloured badge).
	rg_all = rgb[:, :, 0].astype(np.float64) - rgb[:, :, 1]
	gb_all = rgb[:, :, 1].astype(np.float64) - rgb[:, :, 2]

	def colour(c):
		on = line_labels == c[5]
		return float(np.median(rg_all[on])), float(np.median(gb_all[on]))

	rules = [c[:4] for c in candidates]
	rule_colour = {c[:4]: colour(c) for c in candidates}
	thickness = max(2, int(np.median([r[3] for r in rules])))

	# the puzzle is printed in the same black ink as its rules: fainter things are paper
	# texture, the other side of the page showing through, pencil marks...
	rule_ink = float(np.median(darker[horizontal > 0])) if (horizontal > 0).any() else 60.0
	# (the rules themselves don't count: a slightly tilted rule would touch the row above it)
	_coverage_mask = ((mask > 0) & (darker >= 0.45 * rule_ink)
					  & (cv2.dilate(horizontal, np.ones((5, 5), np.uint8)) == 0)).astype(np.uint8)
	# Symbols have the colour of the rules' ink (whatever the light's colour cast is); the edge
	# of a coloured badge doesn't. Colour as (R-G, G-B), compared with the rules' colour.
	rg = rgb[:, :, 0].astype(np.float64) - rgb[:, :, 1]
	gb = rgb[:, :, 1].astype(np.float64) - rgb[:, :, 2]
	on_rule = horizontal > 0
	rule_rg = float(np.median(rg[on_rule])) if on_rule.any() else 0.0
	rule_gb = float(np.median(gb[on_rule])) if on_rule.any() else 0.0

	def without(lines):
		lines = cv2.dilate(lines, np.ones((max(3, thickness // 2) | 1, 3), np.uint8))
		labels, comps = components(cv2.bitwise_and(mask, cv2.bitwise_not(lines)))
		flat = labels.ravel()
		n = len(comps) + 1
		ink = np.bincount(flat, weights=darker.ravel().astype(np.float64), minlength=n)
		c_rg = np.bincount(flat, weights=rg.ravel(), minlength=n)
		c_gb = np.bincount(flat, weights=gb.ravel(), minlength=n)
		keep = []
		for c in comps:
			area = c[4]
			off = np.hypot(c_rg[c[5]] / area - rule_rg, c_gb[c[5]] / area - rule_gb)
			if ink[c[5]] / area >= 0.45 * rule_ink and off < 25:
				keep.append(c)
		return keep

	def symbols(comps, rules, margin=None):
		left = min(r[0] for r in rules)
		right = max(r[0] + r[2] for r in rules)
		if margin is None:
			margin = 0.08 * (right - left)
		min_area = 0.35 * thickness ** 2
		found = []
		for x, y, w, h, area, k in comps:
			if area < min_area or h > 8 * thickness or w > 8 * thickness:
				continue
			# slivers left along a rule's edge: far flatter than any symbol (a dash is ~2:1)
			if h < max(4, 0.3 * thickness) or w > 5 * h:
				continue
			if x + w < left - margin or x > right + margin:
				continue
			found.append(Glyph(x, y, x + w, y + h))
		return group_rows(merge_parts(found))

	# 2. keep the rules that have a puzzle row right above them (not a title's underline,
	#    not text in a badge)
	plain = without(horizontal)
	rows = symbols(plain, rules)
	rules = [r for r in rules if has_puzzle_row_above(rows, r)]
	if rules:
		longest = max(rules, key=lambda r: r[2])
		rules = [r for r in rules if r[3] >= 0.45 * longest[3]
				 and np.hypot(*np.subtract(rule_colour[r], rule_colour[longest])) < 25]
	rules = main_group(rules, rows)
	if not rules:
		raise ExtractionError("Couldn't find the puzzle's lines in the photo.")
	thickness = max(2, int(np.median([r[3] for r in rules])))
	rows = symbols(plain, rules)
	near = [g.h for row in rows for g in row
			if any(abs(g.cy - (r[1] + r[3] / 2)) < 6 * thickness for r in rules)]
	symbol_h = float(np.median(near)) if near else 2 * thickness

	# 3. the division bracket: a vertical bar, much taller than a letter, standing on the left
	#    end of a rule
	vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((int(1.3 * symbol_h), 1), np.uint8))
	bracket_x, bracket_bar = None, None
	for bx, by, bw, bh, _, _ in components(vertical)[1]:
		if bw > 3 * thickness or bw < 0.5 * thickness or bh < 1.5 * symbol_h:
			continue
		top_rule = min(r[1] for r in rules)
		for rx, ry, rw, rh in rules:
			# the bracket's line is the division's top line
			if ry > top_rule + 2 * thickness:
				continue
			if abs(by + bh - (ry + rh)) < 2 * thickness and rx - 2 * thickness <= bx <= rx + 3 * thickness:
				bracket_x, bracket_bar = bx + bw / 2, (bx, by, bw, bh)
		if bracket_x is not None:
			break

	debug = getattr(extract, "debug", None)
	if debug is not None:
		debug.update(mask=mask, rules=list(rules), bracket=bracket_bar, rows_before=rows,
					 thickness=thickness, symbol_h=symbol_h)
	# final symbols: the numbers never stick out past the ends of the puzzle's rules
	lines = horizontal.copy()
	if bracket_bar:
		bx, by, bw, bh = bracket_bar
		lines[by:by + bh, bx:bx + bw] = 255
	rows = symbols(without(lines), rules, margin=0.6 * symbol_h)
	rules.sort(key=lambda r: r[1])
	if debug is not None:
		debug.update(rows_all=rows)
	rows = puzzle_rows(rows, rules)
	if not rows:
		raise ExtractionError("Couldn't find the puzzle's rows in the photo.")
	for r, row in enumerate(rows):
		for g in row:
			g.row = r

	# 3. rows -> words
	if bracket_x is not None:
		words_glyphs = division_words(rows, bracket_x)
	else:
		words_glyphs = rows

	gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
	if classify_x(words_glyphs):
		words = ["".join("-" if g.is_dash() else "x" for g in word) for word in words_glyphs]
		return Extraction(words, words_glyphs, True, bracket_x is not None, rules,
						  gray if keep_gray else None, bracket=bracket_bar)

	words = name_letters(gray, words_glyphs)
	return Extraction(words, words_glyphs, False, bracket_x is not None, rules,
					  gray if keep_gray else None, bracket=bracket_bar)


def merge_parts(glyphs: list[Glyph]) -> list[Glyph]:
	"""Letters printed in two pieces (ה, ק, the dot of a broken stroke) become one symbol:
	symbols are far apart in the puzzle, so pieces that overlap horizontally are one."""
	glyphs = sorted(glyphs, key=lambda g: g.x0)
	if not glyphs:
		return glyphs
	typical_h = float(np.median([g.h for g in glyphs]))
	merged = True
	while merged:
		merged = False
		for a in range(len(glyphs)):
			for b in range(a + 1, len(glyphs)):
				ga, gb = glyphs[a], glyphs[b]
				overlap = min(ga.x1, gb.x1) - max(ga.x0, gb.x0)
				vertical_gap = max(ga.y0, gb.y0) - min(ga.y1, gb.y1)
				size = max(ga.h, gb.h, ga.w, gb.w)
				merged_h = max(ga.y1, gb.y1) - min(ga.y0, gb.y0)
				# pieces of one letter: close, and together still about one letter tall
				if overlap > 0.4 * min(ga.w, gb.w) and vertical_gap < 0.3 * size \
						and merged_h < 1.5 * max(ga.h, gb.h) and merged_h < 2.2 * typical_h:
					glyphs[a] = Glyph(min(ga.x0, gb.x0), min(ga.y0, gb.y0),
									  max(ga.x1, gb.x1), max(ga.y1, gb.y1))
					del glyphs[b]
					merged = True
					break
			if merged:
				break
	return glyphs


def group_rows(glyphs: list[Glyph]) -> list[list[Glyph]]:
	if not glyphs:
		return []
	tall = np.median([g.h for g in glyphs if not g.is_dash()] or [g.h for g in glyphs])
	rows: list[list[Glyph]] = []
	for g in sorted(glyphs, key=lambda g: g.cy):
		if rows and abs(g.cy - np.mean([o.cy for o in rows[-1]])) < 0.55 * tall:
			rows[-1].append(g)
		else:
			rows.append([g])
	return [sorted(row, key=lambda g: g.x0) for row in rows]


def main_group(rules, rows):
	"""The puzzle's rules overlap each other horizontally, with only puzzle rows between them;
	a line elsewhere (in a badge, under a title) is not part of the puzzle."""
	if not rules:
		return []
	groups = [[r] for r in rules]
	def linked(a, b):
		overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
		if overlap < -0.1 * min(a[2], b[2]):
			return False
		top, bottom = sorted((a[1], b[1]))
		left = max(a[0], b[0]) - 0.1 * max(a[2], b[2])
		right = min(a[0] + a[2], b[0] + b[2]) + 0.1 * max(a[2], b[2])
		between = [row for row in rows if top < np.mean([g.cy for g in row]) < bottom
				   and any(left <= g.cx <= right for g in row)]
		return all(is_puzzle_row(row) for row in between)
	merged = True
	while merged:
		merged = False
		for i in range(len(groups)):
			for j in range(i + 1, len(groups)):
				if any(linked(a, b) for a in groups[i] for b in groups[j]):
					groups[i] += groups.pop(j)
					merged = True
					break
			if merged:
				break
	return max(groups, key=lambda g: (len(g), sum(r[2] for r in g)))


def has_puzzle_row_above(rows: list[list[Glyph]], rule) -> bool:
	x, y, w, h = rule[:4]
	# a division's bracket bar stands on its rule too, but it isn't a row of the puzzle
	rows = [row for row in rows if not (len(row) == 1 and row[0].h > 2.8 * row[0].w)]
	above = [row for row in rows if max(g.y1 for g in row) <= y + h
			 and any(x - 0.1 * w <= g.cx <= x + 1.1 * w for g in row)]
	if not above:
		return False
	row = max(above, key=lambda row: max(g.y1 for g in row))
	tall = max(g.h for g in row)
	# a number (2 symbols at least) stands right on top of the rule
	over = [g for g in row if x - 0.1 * w <= g.cx <= x + 1.1 * w]
	return y - max(g.y1 for g in row) < 2.5 * tall and is_puzzle_row(row) and len(over) >= 2


_coverage_mask: Optional[np.ndarray] = None


def is_puzzle_row(row: list[Glyph]) -> bool:
	"""Puzzle rows have a few widely spaced symbols; text has many, close together."""
	if len(row) > 14:
		return False
	if _coverage_mask is not None and len(row) >= 2:
		# share of the row's width that has ink (in the raw mask, before any filtering)
		y0 = min(g.y0 for g in row)
		y1 = max(g.y1 for g in row)
		x0, x1 = row[0].x0, row[-1].x1
		band = _coverage_mask[y0:y1, x0:x1]
		if band.size and (band > 0).any(axis=0).mean() > 0.75:
			return False
	if len(row) < 2:
		return True
	gaps = [b.x0 - a.x1 for a, b in zip(row, row[1:])]
	width = np.median([g.w for g in row])
	return np.median(gaps) > 0.35 * width


def puzzle_rows(rows: list[list[Glyph]], rules) -> list[list[Glyph]]:
	top_rule = min(r[1] for r in rules)
	bottom_rule = max(r[1] for r in rules)
	centers = [np.mean([g.cy for g in row]) for row in rows]

	core = [k for k, c in enumerate(centers) if top_rule - 0 <= c <= bottom_rule]
	# the row(s) right above the first rule and right below the last one
	above = [k for k, c in enumerate(centers) if c < top_rule]
	below = [k for k, c in enumerate(centers) if c > bottom_rule]
	if above:
		core.append(above[-1])
	if below:
		core.append(below[0])
	core = sorted(set(k for k in core if is_puzzle_row(rows[k])))
	if not core:
		return []

	pitch = np.median(np.diff([centers[k] for k in core])) if len(core) > 1 else \
		3 * np.median([g.h for g in rows[core[0]]])

	# extend while the next row is close, looks like a puzzle row and stays within the
	# puzzle's width (a badge's edge next to the puzzle doesn't)
	core_glyphs = [g for k in core for g in rows[k]]
	half = 0.5 * float(np.median([g.w for g in core_glyphs]))
	span = (min(g.x0 for g in core_glyphs) - half, max(g.x1 for g in core_glyphs) + half)
	# a speck of dirt or print (much smaller than the puzzle's symbols) isn't a row
	small = 0.5 * float(np.median([max(g.w, g.h) for g in core_glyphs]))

	def fits(row):
		return is_puzzle_row(row) and all(span[0] <= g.cx <= span[1] for g in row) \
			and max(max(g.w, g.h) for g in row) >= small

	first, last = core[0], core[-1]
	while first > 0 and centers[first] - centers[first - 1] < 1.6 * pitch \
			and fits(rows[first - 1]):
		first -= 1
	while last < len(rows) - 1 and centers[last + 1] - centers[last] < 1.6 * pitch \
			and fits(rows[last + 1]):
		last += 1

	return [rows[k] for k in range(first, last + 1)]


def division_words(rows: list[list[Glyph]], bar_x: int) -> list[list[Glyph]]:
	"""[dividend, divisor, quotient, remainder, sub1, part2, sub2, ...] - the solver's order."""
	if len(rows) < 3:
		raise ExtractionError("This doesn't look like a long division.")
	dividend = [g for g in rows[0] if g.cx < bar_x]
	divisor = [g for g in rows[0] if g.cx > bar_x]
	sub1 = [g for g in rows[1] if g.cx < bar_x]
	quotient = [g for g in rows[1] if g.cx > bar_x]
	middle = rows[2:-1]
	remainder = rows[-1]
	if not (dividend and divisor and sub1 and quotient):
		raise ExtractionError("Couldn't read the division's first rows.")
	return [dividend, divisor, quotient, remainder, sub1] + middle


def classify_x(words: list[list[Glyph]]) -> bool:
	"""x puzzles: most symbols are dashes. Dashes are told from x by height (an x is about
	3 times taller), which doesn't depend on how tight the box around a dash came out."""
	glyphs = [g for w in words for g in w]
	tallest = max(g.h for g in glyphs)
	short = [g for g in glyphs if g.h < 0.5 * tallest]
	if len(short) < 0.3 * len(glyphs):
		return False
	for g in glyphs:
		g.dash = g.h < 0.5 * tallest
	return True


# --------------------------------------------------------------------------------------------
# Letters: which symbols are the same letter
# --------------------------------------------------------------------------------------------
SIZE = 32
CELL = 4


def glyph_image(gray: np.ndarray, g: Glyph, box_h: float) -> np.ndarray:
	"""The symbol as ink (1) on paper (0), on a fixed canvas, keeping its size relative to the
	puzzle's letters (so י stays small next to ו)."""
	pad = 2
	crop = gray[max(0, g.y0 - pad):g.y1 + pad, max(0, g.x0 - pad):g.x1 + pad].astype(np.float32)
	lo, hi = np.percentile(crop, 5), np.percentile(crop, 95)
	ink = np.clip((hi - crop) / max(hi - lo, 1.0), 0, 1)
	scale = (SIZE - 4) / max(box_h + 2 * pad, crop.shape[0], crop.shape[1])
	w = max(1, round(crop.shape[1] * scale))
	h = max(1, round(crop.shape[0] * scale))
	small = cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA)
	canvas = np.zeros((SIZE, SIZE), np.float32)
	ox, oy = (SIZE - w) // 2, (SIZE - h) // 2
	canvas[oy:oy + h, ox:ox + w] = small
	return canvas


def glyph_distance(a: np.ndarray, b: np.ndarray) -> float:
	"""How different two symbols look. Look-alike letters (ה/ח, ו/נ, ד/ר) differ in one small
	spot only, so the most different small region counts most, not just the overall match."""
	best = None
	for dy in (-2, -1, 0, 1, 2):
		for dx in (-2, -1, 0, 1, 2):
			diff = np.abs(a - np.roll(np.roll(b, dy, 0), dx, 1))
			cells = diff.reshape(SIZE // CELL, CELL, SIZE // CELL, CELL).mean(axis=(1, 3))
			score = 0.5 * float(diff.mean()) + float(cells.max())
			if best is None or score < best:
				best = score
	return best


def cluster(distance: np.ndarray, k: int, linkage: str) -> list[int]:
	n = len(distance)
	groups = [[i] for i in range(n)]
	while len(groups) > k:
		best, pair = None, None
		for a in range(len(groups)):
			for b in range(a + 1, len(groups)):
				block = distance[np.ix_(groups[a], groups[b])]
				d = block.mean() if linkage == "average" else block.max()
				if best is None or d < best:
					best, pair = d, (a, b)
		a, b = pair
		groups[a] += groups[b]
		del groups[b]
	labels = [0] * n
	for label, group in enumerate(groups):
		for i in group:
			labels[i] = label
	return labels


def solves_uniquely(words: list[str]) -> bool:
	try:
		solver = puzzle_solver.PuzzleSolver(words)
		solver.solve()
	except Exception:
		return False
	return len(solver.puzzle.all_solutions) == 1


FINE_GROUPS = (13, 16, 19, 22)  # more groups than letters, so every group is one letter
MAY_MERGE = 0.42      # groups closer than this may still turn out to be the same letter
GROUPING_SECONDS = 4.0
LETTERS_SECONDS = 8.0   # then ask the user to type the letters


def group_symbols(distance: np.ndarray, words_glyphs) -> Optional[list[int]]:
	"""Which symbols are the same letter, decided together with the arithmetic.

	The symbols are split into more groups than there are letters (each group is surely a
	single letter). Groups that look alike may be the same letter: the solver tries the
	puzzle with "groups that may share a digit" and keeps the solutions that use exactly
	9 digits. The most likely one (look-alike groups merged, different-looking groups apart)
	gives the letters."""
	deadline = time.monotonic() + GROUPING_SECONDS
	# if a group turns out to hold two letters, nothing solves: split finer and try again
	for fine in FINE_GROUPS:
		if fine > len(distance) or time.monotonic() > deadline:
			break
		labels = _group_symbols(distance, words_glyphs, fine, deadline)
		if labels is not None:
			return labels
	return None


def _group_symbols(distance, words_glyphs, fine, deadline) -> Optional[list[int]]:
	n = len(distance)
	labels = cluster(distance, fine, "complete")
	k = max(labels) + 1
	members = [[i for i in range(n) if labels[i] == g] for g in range(k)]
	group_d = np.array([[distance[np.ix_(members[a], members[b])].mean() for b in range(k)]
						for a in range(k)])
	symbols = [chr(ord("A") + g) for g in range(k)]
	# each group may merge only with its nearest look-alikes (keeps the search small)
	near = {a: set(sorted((b for b in range(k) if b != a and group_d[a, b] < MAY_MERGE),
						  key=lambda b: group_d[a, b])[:3]) for a in range(k)}
	compat = {symbols[a]: {symbols[b] for b in range(k) if b in near[a] or a in near[b]}
			  for a in range(k)}

	words = to_words(words_glyphs, labels, symbols)
	try:
		solver = puzzle_solver.PuzzleSolver(words)
		solver.puzzle.group_compat = compat
		solver.puzzle.group_deadline = deadline
		solutions = solver.puzzle.solver.find_all(solver.puzzle)
	except Exception:  # including TimeoutError: fall back to plain clustering
		return None
	if not solutions:
		return None

	def cost(nums):
		digit_of = {}
		for word, num in zip(solver.puzzle.words, nums):
			for symbol, d in zip(word, num):
				digit_of[symbol] = d
		total = 0.0
		for a in range(k):
			for b in range(a + 1, k):
				same = digit_of[symbols[a]] == digit_of[symbols[b]]
				# merging costs the distance; keeping look-alikes apart costs their closeness
				total += group_d[a, b] if same else max(0.0, MAY_MERGE - group_d[a, b])
		return total, digit_of

	best_cost, digit_of = min((cost(nums) for nums in solutions), key=lambda c: c[0])
	digits = sorted(set(digit_of.values()))
	return [digits.index(digit_of[symbols[labels[i]]]) for i in range(n)]


def candidate_labelings(distance: np.ndarray, words_glyphs=None):
	"""Groupings into 9 letters, most likely first."""
	if words_glyphs is not None:
		labels = group_symbols(distance, words_glyphs)
		if labels is not None:
			yield labels
	if len(distance) < 9:
		return
	for linkage in ("complete", "average"):
		yield cluster(distance, 9, linkage)
	# a letter split in two by the clustering: cluster into 10 or 11 and merge the closest
	for linkage in ("complete", "average"):
		for k in (10, 11):
			if k > len(distance):
				continue
			labels = cluster(distance, k, linkage)
			members = [[i for i in range(len(labels)) if labels[i] == g] for g in range(k)]
			pairs = sorted(((distance[np.ix_(members[a], members[b])].mean(), a, b)
							for a in range(k) for b in range(a + 1, k)))[:8]
			for merges in itertools.combinations(pairs, k - 9):
				parent = list(range(k))

				def root(g):
					while parent[g] != g:
						g = parent[g]
					return g

				for _, a, b in merges:
					parent[root(a)] = root(b)
				roots = sorted({root(g) for g in range(k)})
				if len(roots) == 9:
					yield [roots.index(root(labels[i])) for i in range(len(labels))]


def name_letters(gray: np.ndarray, words_glyphs: list[list[Glyph]]) -> list[str]:
	glyphs = [g for w in words_glyphs for g in w]
	box_h = float(np.percentile([g.h for g in glyphs], 75))
	images = [glyph_image(gray, g, box_h) for g in glyphs]
	n = len(images)
	distance = np.zeros((n, n))
	for a in range(n):
		for b in range(a + 1, n):
			distance[a, b] = distance[b, a] = glyph_distance(images[a], images[b])

	names = letter_names(images)
	give_up = time.monotonic() + LETTERS_SECONDS
	for labels in candidate_labelings(distance, words_glyphs):
		if time.monotonic() > give_up:
			break
		words = to_words(words_glyphs, labels, names(labels))
		if solves_uniquely(words):
			for g, label in zip(glyphs, labels):
				g.label = label
			return words
	raise ExtractionError("Couldn't tell the letters apart - please type them.")


def to_words(words_glyphs, labels, label_names) -> list[str]:
	words, i = [], 0
	for word in words_glyphs:
		visual = "".join(label_names[labels[i + m]] for m in range(len(word)))
		words.append(visual[::-1])  # Hebrew is written right to left
		i += len(word)
	return words


_templates: Optional[list[np.ndarray]] = None
TEMPLATES_FILE = Path(__file__).parent / "letter_templates.npz"


def load_templates() -> list[np.ndarray]:
	"""One image per letter of HEBREW: from the newspaper's own glyphs when we have seen the
	letter (tools/build_letter_templates.py), otherwise drawn with the closest free font."""
	global _templates
	if _templates is None:
		real = {}
		if TEMPLATES_FILE.exists():
			data = np.load(TEMPLATES_FILE)
			real = dict(zip([str(l) for l in data["letters"]], data["images"]))
		font = ImageFont.truetype(str(Path(__file__).parent / "fonts" / "NotoSerifHebrew.ttf"), 80)
		_templates = []
		for letter in HEBREW:
			if letter in real:
				_templates.append(real[letter])
				continue
			tile = Image.new("L", (140, 160), 255)
			ImageDraw.Draw(tile).text((70, 80), letter, font=font, fill=0, anchor="mm")
			arr = np.asarray(tile)
			ys, xs = np.nonzero(arr < 128)
			g = Glyph(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
			# a full letter is ~58px tall at this font size
			_templates.append(glyph_image(arr, g, 58))
	return _templates


def letter_names(images):
	"""Gives every group a Hebrew letter that looks like it (only for showing the words: the
	solver doesn't care which letter it is)."""
	templates = load_templates()

	def names(labels):
		k = max(labels) + 1
		means = [np.mean([img for img, l in zip(images, labels) if l == label], axis=0)
				 for label in range(k)]
		scores = np.array([[glyph_distance(m, t) for t in templates] for m in means])
		# every group gets a different letter, the surest matches first
		result, taken = {}, set()
		for _ in range(k):
			best = None
			for label in range(k):
				if label in result:
					continue
				for t in range(len(HEBREW)):
					if t not in taken and (best is None or scores[label, t] < best[0]):
						best = (scores[label, t], label, t)
			_, label, t = best
			result[label] = HEBREW[t]
			taken.add(t)
		return result

	return names
