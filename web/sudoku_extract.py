"""Reads the sudokus on a newspaper page photo.

The grids are printed with thick blue lines around the 3x3 boxes (the thin cell lines are
grey) and black digits. Every box is a hole in the blue-line mask: its four corners are
measured separately, so a bent page still maps every cell to the right place. The digits are
read by comparing them with templates learned from the examples, and the solver checks the
reading (a misread digit almost never leaves exactly one solution).
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from nums import sudoku

TEMPLATES_FILE = Path(__file__).with_name("digit_templates.npz")
DIGIT_W, DIGIT_H = 20, 28  # a digit is compared at this size (aspect ratio kept)
CELL = 48  # a cell is looked at in a CELL x CELL square


class SudokuError(ValueError):
	pass


@dataclass
class Grid:
	boxes: list[np.ndarray]  # 9 quads (4x2 corners: tl, tr, br, bl), row by row
	givens: list[int] = field(default_factory=lambda: [0] * 81)
	confidence: list[float] = field(default_factory=lambda: [1.0] * 81)
	alternatives: dict = field(default_factory=dict)  # cell -> next best digit
	solution: Optional[list[int]] = None
	diagonal: bool = False

	def outline(self) -> tuple[float, float, float, float]:
		pts = np.vstack(self.boxes)
		return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())

	def cell_quad(self, cell: int) -> np.ndarray:
		"""Corners of a cell, from its box's corners (bilinear inside the box)."""
		r, c = divmod(cell, 9)
		box = self.boxes[(r // 3) * 3 + c // 3]
		r0, c0 = r % 3, c % 3

		def at(u, v):  # u across, v down, 0..1 inside the box
			tl, tr, br, bl = box
			top = tl + (tr - tl) * u
			bottom = bl + (br - bl) * u
			return top + (bottom - top) * v

		return np.array([at(c0 / 3, r0 / 3), at((c0 + 1) / 3, r0 / 3),
						 at((c0 + 1) / 3, (r0 + 1) / 3), at(c0 / 3, (r0 + 1) / 3)], np.float32)

	def cell_center(self, cell: int) -> tuple[float, float]:
		q = self.cell_quad(cell)
		return float(q[:, 0].mean()), float(q[:, 1].mean())

	def cell_size(self, cell: int) -> float:
		q = self.cell_quad(cell)
		return float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


# --------------------------------------------------------------------------------------------
# Finding the grids
# --------------------------------------------------------------------------------------------
def relative_blueness(rgb: np.ndarray) -> np.ndarray:
	"""How much bluer than the paper around it every pixel is (the light colours the paper
	differently across a photo; a printed blue line is bluer than its own surroundings)."""
	big = max(rgb.shape[:2])
	blue = rgb[:, :, 2].astype(np.float32) - rgb[:, :, 0]
	around = cv2.medianBlur(np.clip(blue + 128, 0, 255).astype(np.uint8), int(0.05 * big) | 1)
	return blue - (around.astype(np.float32) - 128)


def blue_mask(rgb: np.ndarray) -> np.ndarray:
	"""The thick blue box lines: darker and bluer than the paper around them, and thicker
	than the thin cell lines (the shading of the diagonal cells is neither)."""
	big = max(rgb.shape[:2])
	gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
	k = int(0.015 * big) | 1
	paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))  # lines erased
	line = ((paper - gray) > 20) & (relative_blueness(rgb) > 8)
	mask = line.astype(np.uint8) * 255
	thick = max(3, int(0.0035 * big))  # thinner than a box line, thicker than a cell line
	mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((thick, thick), np.uint8))
	# bridge small breaks in the lines (a smudge, a fold)
	c = max(3, round(0.004 * big)) | 1
	return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((c, c), np.uint8))


def corners(contour: np.ndarray) -> np.ndarray:
	"""The 4 corners (tl, tr, br, bl) of a roughly square outline."""
	pts = contour.reshape(-1, 2).astype(np.float32)
	s, d = pts.sum(1), pts[:, 0] - pts[:, 1]
	return np.array([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]], np.float32)


def place_boxes(outline: np.ndarray, quads: list[np.ndarray]) -> Optional[list[np.ndarray]]:
	"""The 9 boxes row by row. Each box found goes to its slot of the 3x3 layout (by where it
	sits inside the grid's outline); a missing box (its border broken by a smudge, so it
	wasn't a closed hole) is its neighbour moved by one box: boxes are evenly spaced."""
	to_unit = cv2.getPerspectiveTransform(outline, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
	slots: dict[tuple[int, int], np.ndarray] = {}
	for q in quads:
		u, v = cv2.perspectiveTransform(q.mean(0).reshape(1, 1, 2), to_unit)[0, 0]
		slot = (min(2, max(0, int(v * 3))), min(2, max(0, int(u * 3))))
		if slot in slots:
			return None  # two boxes in one slot: not a sudoku grid
		slots[slot] = q
	for _ in range(3):  # fill missing boxes from neighbours (a few passes for chains)
		for r in range(3):
			for c in range(3):
				if (r, c) in slots:
					continue
				for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
					a, b = (r + dr, c + dc), (r + 2 * dr, c + 2 * dc)
					if a in slots and b in slots:
						slots[(r, c)] = slots[a] + (slots[a] - slots[b])
						break
	if len(slots) != 9:
		return None
	return [slots[(r, c)] for r in range(3) for c in range(3)]


def find_grids(image: Image.Image) -> list[Grid]:
	"""Every sudoku grid on the page, in reading order of the page (top row first; right to
	left, as a Hebrew page is read)."""
	rgb = np.asarray(image.convert("RGB"))
	H, W = rgb.shape[:2]
	mask = blue_mask(rgb)
	contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
	if hierarchy is None:
		return []
	hierarchy = hierarchy[0]

	# holes (the boxes) grouped by the blue shape around them (a grid)
	holes_of: dict[int, list] = {}
	min_box = (0.03 * min(H, W)) ** 2
	for i, contour in enumerate(contours):
		parent = hierarchy[i][3]
		if parent < 0:
			continue
		x, y, w, h = cv2.boundingRect(contour)
		area = cv2.contourArea(contour)
		if area < min_box or area < 0.6 * w * h:
			continue
		if 0.6 < w / h < 1.6:
			holes_of.setdefault(parent, []).append(corners(contour))
		elif 1.6 <= w / h < 2.6 or 1.6 <= h / w < 2.6:
			# two boxes whose line between them is broken: split in the middle
			tl, tr, br, bl = corners(contour)
			if w > h:
				top, bottom = (tl + tr) / 2, (bl + br) / 2
				halves = [np.array([tl, top, bottom, bl]), np.array([top, tr, br, bottom])]
			else:
				left, right = (tl + bl) / 2, (tr + br) / 2
				halves = [np.array([tl, tr, right, left]), np.array([left, right, br, bl])]
			holes_of.setdefault(parent, []).extend(h.astype(np.float32) for h in halves)

	grids = []
	for parent, holes in holes_of.items():
		if not 6 <= len(holes) <= 9:
			continue
		areas = [cv2.contourArea(h.reshape(-1, 1, 2)) for h in holes]
		if max(areas) > 2.0 * min(areas):
			continue
		boxes = place_boxes(corners(contours[parent]), holes)
		if boxes is not None:
			grids.append(Grid(boxes=boxes))

	if not grids:
		return []
	# page order: rows of grids from the top, each row from the right (Hebrew page)
	size = np.median([g.outline()[3] - g.outline()[1] for g in grids])
	grids.sort(key=lambda g: (round(g.outline()[1] / (0.5 * size)), -g.outline()[0]))
	return grids


# --------------------------------------------------------------------------------------------
# Reading the digits
# --------------------------------------------------------------------------------------------
def cell_image(gray: np.ndarray, blueness: np.ndarray, quad: np.ndarray) -> np.ndarray:
	"""The cell straightened to CELL x CELL: ink 0..1 (dark, not blue), border trimmed."""
	target = np.array([[0, 0], [CELL, 0], [CELL, CELL], [0, CELL]], np.float32)
	m = cv2.getPerspectiveTransform(quad, target)
	g = cv2.warpPerspective(gray, m, (CELL, CELL), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
	b = cv2.warpPerspective(blueness, m, (CELL, CELL), borderMode=cv2.BORDER_REPLICATE)
	paper = float(np.percentile(g, 75))
	ink = np.clip((paper - g - 25) / 60, 0, 1)
	ink[b > 20] = 0  # blue lines and blue shading are not ink
	margin = CELL // 8  # thin lines and the thick lines' edges
	ink[:margin], ink[-margin:], ink[:, :margin], ink[:, -margin:] = 0, 0, 0, 0
	return ink


def digit_shape(ink: np.ndarray) -> Optional[np.ndarray]:
	"""The digit in the cell, scaled to DIGIT_H tall (aspect kept), or None if empty."""
	binary = (ink > 0.35).astype(np.uint8)
	n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
	best, best_score = 0, 0
	for k in range(1, n):
		x, y, w, h, area = stats[k]
		if h < 0.3 * CELL or area < 0.02 * CELL * CELL:
			continue  # specks, the other side of the page showing through
		if abs(cents[k][0] - CELL / 2) > 0.22 * CELL or abs(cents[k][1] - CELL / 2) > 0.22 * CELL:
			continue  # printed digits are centred; this is a line's edge or a mark
		dist = np.hypot(cents[k][0] - CELL / 2, cents[k][1] - CELL / 2)
		score = area / (1 + dist)
		if score > best_score:
			best, best_score = k, score
	if not best:
		return None
	x, y, w, h, _ = stats[best]
	crop = ink[y:y + h, x:x + w] * (labels[y:y + h, x:x + w] == best)
	scale = DIGIT_H / h
	new_w = max(1, min(DIGIT_W, round(w * scale)))
	digit = cv2.resize(crop, (new_w, DIGIT_H), interpolation=cv2.INTER_AREA)
	out = np.zeros((DIGIT_H, DIGIT_W), np.float32)
	x0 = (DIGIT_W - new_w) // 2
	out[:, x0:x0 + new_w] = digit
	return out


_templates: Optional[dict] = None


def templates() -> dict:
	global _templates
	if _templates is None:
		data = np.load(TEMPLATES_FILE)
		_templates = {int(k): data[k] for k in data.files}
	return _templates


def classify(shape: np.ndarray) -> list[tuple[float, int]]:
	"""(distance, digit) for every digit, nearest first."""
	scores = []
	for digit, samples in templates().items():
		d = min(float(np.mean(np.abs(shape - s))) for s in samples)
		scores.append((d, digit))
	return sorted(scores)


def read_grid(gray: np.ndarray, blueness: np.ndarray, grid: Grid, with_shapes: bool = False):
	shapes = {}
	for cell in range(81):
		shape = digit_shape(cell_image(gray, blueness, grid.cell_quad(cell)))
		if shape is None:
			continue
		shapes[cell] = shape
		if with_shapes:
			continue
		ranked = classify(shape)
		grid.givens[cell] = ranked[0][1]
		grid.confidence[cell] = ranked[1][0] - ranked[0][0]
		grid.alternatives[cell] = ranked[1][1]
	return shapes


def solve_grid(grid: Grid):
	"""Solves the grid; if the reading leaves no single solution, the least certain digits are
	swapped for their second-best reading, one at a time."""
	try:
		grid.solution, grid.diagonal = sudoku.solve(grid.givens)
		return
	except ValueError:
		pass
	doubtful = sorted(grid.alternatives, key=lambda c: grid.confidence[c])[:6]
	for cell in doubtful:
		original = grid.givens[cell]
		# its second-best reading, or no digit at all (a mark mistaken for a digit)
		for replacement in (grid.alternatives[cell], 0):
			grid.givens[cell] = replacement
			try:
				grid.solution, grid.diagonal = sudoku.solve(grid.givens)
				return
			except ValueError:
				pass
		grid.givens[cell] = original
	raise SudokuError("Couldn't read one of the sudokus - please retake the photo.")


def page_arrays(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
	rgb = np.asarray(image.convert("RGB"))
	gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
	return gray, relative_blueness(rgb)


def extract(image: Image.Image) -> list[Grid]:
	grids = find_grids(image)
	if not grids:
		raise SudokuError("Couldn't find a sudoku in the photo.")
	gray, blueness = page_arrays(image)
	for grid in grids:
		read_grid(gray, blueness, grid)
		solve_grid(grid)
	return grids
