"""Finds the crossword grid in a newspaper photo: its outline, size and black cells.

The grid is the largest dark-bordered quadrilateral on the page. It is straightened; the white
cells are the enclosed white squares inside it, and each gets its row and column by stepping from
neighbour to neighbour, which follows a bent page. Places with no white cell are black. Rows come
back as grid.py wants them: cells from right to left.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from crossword.grid import BLACK

WORK = 900  # the straightened grid's longer side, in pixels


class CrosswordError(ValueError):
	pass


@dataclass
class Grid:
	rows: list  # strings, right to left; '#' black, '.' open
	quad: np.ndarray  # the grid's outline in the photo: top-left, top-right, bottom-right, bottom-left
	centers: dict  # (row, col from the right) -> (x, y) of the cell's middle in the photo
	side: float  # a cell's side in the photo, in pixels

	@property
	def size(self):
		return len(self.rows[0]), len(self.rows)  # columns, rows

	def cell_center(self, r, c):
		return self.centers[(r, c)]


def load_gray(source) -> np.ndarray:
	image = source if isinstance(source, Image.Image) else Image.open(source)
	return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(image).convert("RGB")), cv2.COLOR_RGB2GRAY)


def outline(gray: np.ndarray) -> np.ndarray:
	th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
	contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if not contours:
		raise CrosswordError("no grid found")
	c = max(contours, key=cv2.contourArea)
	pts = c.reshape(-1, 2).astype(np.float32)
	s, d = pts.sum(1), pts[:, 0] - pts[:, 1]
	return np.array([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]], np.float32)


def cells_of(warped: np.ndarray):
	"""The cells: areas enclosed by the grid lines, of about the same size (a black cell's inside
	is one too: it is evenly dark). Returns their centroids, mean brightness and the typical cell
	side (in the straightened image)."""
	ink = cv2.adaptiveThreshold(warped, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 10)
	count, labels, stats, centroids = cv2.connectedComponentsWithStats(255 - ink, connectivity=4)
	brightness = np.bincount(labels.ravel(), weights=warped.ravel().astype(float), minlength=count)
	brightness /= np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
	w, h = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
	area = stats[:, cv2.CC_STAT_AREA]
	big = max(warped.shape)
	ok = ((w > big / 30) & (h > big / 30) & (w < big / 5) & (h < big / 5)
		  & (w < 1.6 * h) & (h < 1.6 * w) & (area > 0.5 * w * h))
	ok[0] = False
	if ok.sum() < 20:
		raise CrosswordError("no grid found")
	side = float(np.median(np.sqrt(w[ok] * h[ok])))
	ok &= (w > 0.6 * side) & (h > 0.6 * side) & (w < 1.4 * side) & (h < 1.4 * side)
	return centroids[ok], brightness[ok], side + 2  # the line between two cells belongs half to each


def lattice(points: np.ndarray, side: float) -> dict:
	"""Gives every cell its (row, column from the right) by stepping from neighbour to
	neighbour, so a bent page is followed. Returns index -> (row, col)."""
	start = int(np.argmin(points[:, 1] - points[:, 0]))  # the top-right cell
	where = {start: (0, 0)}
	taken = {(0, 0): start}
	queue = [start]
	while queue:
		i = queue.pop(0)
		r, c = where[i]
		d = points - points[i]
		near = np.where(np.hypot(d[:, 0], d[:, 1]) < 1.6 * side)[0]
		for j in near:
			if j in where:
				continue
			dr, dc = d[j, 1] / side, -d[j, 0] / side
			if abs(dr - round(dr)) > 0.3 or abs(dc - round(dc)) > 0.3:
				continue
			spot = (r + round(dr), c + round(dc))
			if spot in taken:
				continue
			where[j], taken[spot] = spot, j
			queue.append(j)
	if len(where) < 0.9 * len(points):
		raise CrosswordError("the cells don't form a grid")
	r0 = min(r for r, _ in where.values())
	c0 = min(c for _, c in where.values())
	return {i: (r - r0, c - c0) for i, (r, c) in where.items()}


def find_grid(source) -> Grid:
	gray = load_gray(source)
	quad = outline(gray)
	w = int(np.linalg.norm(quad[1] - quad[0]))
	h = int(np.linalg.norm(quad[3] - quad[0]))
	if min(w, h) < 0.15 * max(gray.shape):
		raise CrosswordError("no grid found")
	scale = WORK / max(w, h)
	w, h = int(w * scale), int(h * scale)
	M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
	warped = cv2.warpPerspective(gray, M, (w, h))
	points, brightness, side = cells_of(warped)
	where = lattice(points, side)
	rows = 1 + max(r for r, _ in where.values())
	cols = 1 + max(c for _, c in where.values())
	if not (7 <= cols <= 21 and 7 <= rows <= 21):
		raise CrosswordError(f"unlikely grid size {cols}x{rows}")
	paper = np.percentile(warped, 90)
	center = {spot: points[i] for i, spot in where.items() if brightness[i] >= 0.5 * paper}

	# a place with no light cell is black, unless it is light (a white cell the search missed)
	steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
	half = int(0.25 * side)
	lines = []
	for r in range(rows):
		line = ""
		for c in range(cols):
			if (r, c) in center:
				line += "."
				continue
			guesses = [center[(r + dr, c + dc)] - np.array([-dc * side, dr * side])  # neighbour minus its offset
					   for dr, dc in steps if (r + dr, c + dc) in center]
			if not guesses:
				line += BLACK
				continue
			x, y = np.mean(guesses, axis=0).astype(int)
			patch = warped[max(0, y - half):y + half, max(0, x - half):x + half]
			if patch.size and patch.mean() < 0.5 * paper:
				line += BLACK
			else:
				line += "."
				center[(r, c)] = np.array([x, y], float)
		lines.append(line)
	if any(set(line) == {BLACK} for line in lines) or any(set(col) == {BLACK} for col in zip(*lines)):
		raise CrosswordError("the grid has an empty row or column")

	flat = "".join(lines)
	black = flat.count(BLACK) / len(flat)
	cells = [(r, c) for r in range(rows) for c in range(cols)]
	rotated = sum(lines[r][c] == lines[rows - 1 - r][cols - 1 - c] for r, c in cells)
	mirrored = sum(lines[r][c] == lines[r][cols - 1 - c] for r, c in cells)
	if not (0.08 <= black <= 0.4 and max(rotated, mirrored) / len(flat) >= 0.9):
		raise CrosswordError("the grid doesn't look like a crossword")

	# back to the photo
	inverse = np.linalg.inv(M)
	spots = list(center)
	pts = cv2.perspectiveTransform(np.float32([center[s] for s in spots]).reshape(-1, 1, 2), inverse).reshape(-1, 2)
	return Grid(lines, quad, {s: tuple(map(float, p)) for s, p in zip(spots, pts)}, side / scale)
