"""Sudoku solver: classic and diagonal (both main diagonals also hold 1-9).

A grid is 81 numbers, row by row, 0 for an empty cell. The search fills the cell with the
fewest candidates first (bit masks), which solves newspaper sudokus in milliseconds.
"""
from typing import Iterator, Optional

ALL = 0x3FE  # bits 1..9


def _units(diagonal: bool) -> list[list[int]]:
	units = [[r * 9 + c for c in range(9)] for r in range(9)]
	units += [[r * 9 + c for r in range(9)] for c in range(9)]
	units += [[(br + r) * 9 + bc + c for r in range(3) for c in range(3)]
			  for br in (0, 3, 6) for bc in (0, 3, 6)]
	if diagonal:
		units.append([i * 9 + i for i in range(9)])
		units.append([i * 9 + 8 - i for i in range(9)])
	return units


_PEERS = {}


def _peers(diagonal: bool) -> list[tuple[int, ...]]:
	if diagonal not in _PEERS:
		units = _units(diagonal)
		_PEERS[diagonal] = [tuple(sorted({p for u in units if cell in u for p in u} - {cell}))
							for cell in range(81)]
	return _PEERS[diagonal]


def parse(text: str) -> list[int]:
	"""9 lines of 9 characters (digits; '.', '0', '-' or a space for an empty cell)."""
	rows = [line.strip() for line in text.strip().splitlines() if line.strip()]
	cells = []
	for row in rows:
		row = row.replace(" ", "").replace("|", "")
		cells += [int(ch) if ch.isdigit() else 0 for ch in row]
	if len(cells) != 81:
		raise ValueError("A sudoku needs 9 rows of 9 cells.")
	return cells


def is_consistent(grid: list[int], diagonal: bool = False) -> bool:
	"""No digit twice in a row, column, box (or diagonal)."""
	for unit in _units(diagonal):
		seen = [grid[i] for i in unit if grid[i]]
		if len(seen) != len(set(seen)):
			return False
	return True


def solutions(grid: list[int], diagonal: bool = False, limit: int = 2) -> list[list[int]]:
	"""Up to `limit` solutions (2 is enough to tell whether the solution is unique)."""
	if len(grid) != 81 or not is_consistent(grid, diagonal):
		return []
	peers = _peers(diagonal)
	cells = list(grid)
	found: list[list[int]] = []

	def candidates(i: int) -> int:
		mask = ALL
		for p in peers[i]:
			if cells[p]:
				mask &= ~(1 << cells[p])
		return mask

	def search() -> bool:
		best, best_mask, best_count = -1, 0, 10
		for i in range(81):
			if cells[i] == 0:
				mask = candidates(i)
				count = bin(mask).count("1")
				if count < best_count:
					best, best_mask, best_count = i, mask, count
					if count <= 1:
						break
		if best < 0:
			found.append(list(cells))
			return len(found) >= limit
		for d in range(1, 10):
			if best_mask & (1 << d):
				cells[best] = d
				if search():
					return True
		cells[best] = 0
		return False

	search()
	return found


def solve(grid: list[int], diagonal: Optional[bool] = None) -> tuple[list[int], bool]:
	"""The unique solution and whether the diagonal rule was used.

	diagonal=None works it out: a classic sudoku has one solution with the classic rules; a
	diagonal one needs its diagonals to have only one (and that solution also satisfies the
	classic rules, so asking the classic rules first never picks a wrong answer)."""
	for diag in ((False, True) if diagonal is None else (diagonal,)):
		found = solutions(grid, diag)
		if len(found) == 1:
			return found[0], diag
	raise ValueError("This sudoku has no single solution - please check the digits.")


def to_text(grid: list[int]) -> str:
	return "\n".join("".join(str(v) if v else "." for v in grid[r * 9:r * 9 + 9]) for r in range(9))


def iter_rows(grid: list[int]) -> Iterator[list[int]]:
	for r in range(9):
		yield grid[r * 9:r * 9 + 9]
