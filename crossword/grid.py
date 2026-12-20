"""Crossword grid geometry: numbering and slots, Hebrew style.

A grid is a list of rows, top to bottom; each row a string of cells from RIGHT to LEFT (the order
a Hebrew reader meets them); '#' is a black cell, anything else an open cell. Column 0 is the
rightmost. Numbers go row by row from the top, each row from the right: a cell gets the next
number if an across word (leftwards) or a down word starts in it.
"""
from dataclasses import dataclass

BLACK = "#"


@dataclass(frozen=True)
class Slot:
	number: int
	direction: str  # "across" (right to left) or "down"
	cells: tuple  # (row, col) from the first letter to the last

	@property
	def length(self) -> int:
		return len(self.cells)


def is_open(grid, r, c) -> bool:
	return 0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] != BLACK


def slots(grid) -> list[Slot]:
	found, number = [], 0
	for r in range(len(grid)):
		for c in range(len(grid[0])):
			if not is_open(grid, r, c):
				continue
			across = not is_open(grid, r, c - 1) and is_open(grid, r, c + 1)
			down = not is_open(grid, r - 1, c) and is_open(grid, r + 1, c)
			if not (across or down):
				continue
			number += 1
			if across:
				cells, k = [], c
				while is_open(grid, r, k):
					cells.append((r, k))
					k += 1
				found.append(Slot(number, "across", tuple(cells)))
			if down:
				cells, k = [], r
				while is_open(grid, k, c):
					cells.append((k, c))
					k += 1
				found.append(Slot(number, "down", tuple(cells)))
	return found


def word(grid, slot: Slot) -> str:
	return "".join(grid[r][c] for r, c in slot.cells)


def black_pattern(grid) -> list[str]:
	"""'#' and '.' only, rows right to left (as the grid strings)."""
	return ["".join(BLACK if ch == BLACK else "." for ch in row) for row in grid]
