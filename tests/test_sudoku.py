import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nums import sudoku
from web import extract as letters_extract, render, sudoku_extract as sx
from web.app import app

ROOT = Path(__file__).resolve().parent.parent
SUDOKU = ROOT / "examples" / "sudoku"
ANSWERS = json.loads((SUDOKU / "answers.json").read_text())
LETTER_PHOTOS = list(json.loads((ROOT / "examples" / "answers.json").read_text()))


def grid(rows):
	return sudoku.parse("\n".join(rows))


def is_valid(solution, diagonal):
	full = all(solution) and len(solution) == 81
	return full and sudoku.is_consistent(solution, diagonal)


@pytest.mark.parametrize("photo,position", [(p, pos) for p, g in ANSWERS.items() for pos in g])
def test_example_grids_solve_uniquely(photo, position):
	truth = ANSWERS[photo][position]
	givens = grid(truth["givens"])
	solution, diagonal = sudoku.solve(givens)
	assert diagonal == (truth["kind"] == "diagonal")
	assert is_valid(solution, diagonal)
	assert all(g == 0 or g == s for g, s in zip(givens, solution))


def test_diagonal_needs_its_rule():
	diag = next(g for p in ANSWERS.values() for g in p.values() if g["kind"] == "diagonal")
	assert len(sudoku.solutions(grid(diag["givens"]), diagonal=False)) == 2
	assert len(sudoku.solutions(grid(diag["givens"]), diagonal=True)) == 1


def test_unsolvable_grid_is_reported():
	bad = grid(["11......."] + ["........."] * 8)
	with pytest.raises(ValueError):
		sudoku.solve(bad)


def page(photo):
	return letters_extract.prepare(render.load_photo((SUDOKU / photo).read_bytes()))


@pytest.mark.parametrize("photo", list(ANSWERS))
def test_example_page_is_read_exactly(photo):
	image = page(photo)
	grids = sx.extract(image)
	assert len(grids) == len(ANSWERS[photo])
	W, H = image.size
	for g in grids:
		x0, y0, x1, y1 = g.outline()
		position = ("top" if (y0 + y1) / 2 < H / 2 else "bottom") + "-" + \
			("left" if (x0 + x1) / 2 < W / 2 else "right")
		assert g.givens == grid(ANSWERS[photo][position]["givens"]), position
		assert is_valid(g.solution, g.diagonal)


@pytest.mark.parametrize("photo", LETTER_PHOTOS)
def test_letters_photos_are_not_sudokus(photo):
	image = letters_extract.prepare(render.load_photo((ROOT / "examples" / photo).read_bytes()))
	assert sx.find_grids(image) == []


def test_api_solves_a_sudoku_page():
	photo = next(iter(ANSWERS))
	with TestClient(app) as client:
		res = client.post("/api/solve", files={"photo": ("p.jpg", (SUDOKU / photo).read_bytes(), "image/jpeg")})
	assert res.status_code == 200, res.text
	body = res.json()
	assert body["name"] == "Sudoku"
	assert len(body["solution"]) == 4
	assert sum(s.startswith("diagonal") for s in body["solution"]) == 1
	assert body["image"].startswith("data:image/jpeg;base64,")


def test_api_lists_every_puzzle_found():
	photo = next(iter(ANSWERS))
	with TestClient(app) as client:
		res = client.post("/api/solve", files={"photo": ("p.jpg", (SUDOKU / photo).read_bytes(), "image/jpeg")})
	body = res.json()
	assert [p["kind"] for p in body["puzzles"]] == ["סודוקו"]  # no letters puzzle on a sudoku page


def test_api_letters_photo_lists_one_puzzle():
	photo = LETTER_PHOTOS[0]
	with TestClient(app) as client:
		res = client.post("/api/solve", files={"photo": ("p.jpg", (ROOT / "examples" / photo).read_bytes(), "image/jpeg")})
	assert res.status_code == 200, res.text
	assert [p["kind"] for p in res.json()["puzzles"]] == ["אותיות ומספרים"]
