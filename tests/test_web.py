import io
import json
from pathlib import Path

import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from web import render  # noqa: E402
from web.app import app  # noqa: E402

WORDS = ['שטח', 'של', 'ייטי', 'ונוף', 'ידידי']
client = TestClient(app)


def test_layout():
	layout = render.solve_layout(WORDS)
	assert layout.rows == 5 and layout.missing == 9
	assert [c.digit for c in layout.row_cells(4)] == list("40404")
	assert layout.underlines == [(1, 2, 4), (3, 0, 4)]


def test_letters_found_in_sample_photo():
	photo = Image.open("image/2.png").convert("RGBA")
	layout = render.solve_layout(WORDS)
	gray = render.np.asarray(photo.convert("L"))
	boxes = render.locate_letters(gray, layout)
	assert len(boxes) == len(layout.cells)
	# rows top to bottom, letters left to right
	for row in range(layout.rows):
		cells = layout.row_cells(row)
		xs = [boxes[(c.row, c.col)].cx for c in cells]
		assert xs == sorted(xs)


def test_api_paper():
	response = client.post("/api/solve", data={"words": "\n".join(WORDS)})
	assert response.status_code == 200, response.text
	body = response.json()
	assert body["solution"] == ['518', '78', '4144', '3626', '40404']
	assert body["image"].startswith("data:image/png;base64,")


def test_api_photo():
	with open("image/2.png", "rb") as f:
		response = client.post(
			"/api/solve",
			data={"words": "\n".join(WORDS), "crop": "0,0,162,180", "position": "corner"},
			files={"photo": ("2.png", f, "image/png")},
		)
	assert response.status_code == 200, response.text
	assert response.json()["image"].startswith("data:image/jpeg;base64,")


def test_api_bad_input():
	assert client.post("/api/solve", data={"words": "אב\nגד"}).status_code == 400
	assert client.post("/api/solve", data={"words": "אב\nאב\nאב\nאב"}).status_code == 422


EXAMPLE = "tests/division_x_2929.jpg"  # newspaper puzzle no. 2929


def test_extract_division_x_photo():
	from web import extract
	found = extract.extract(Image.open(EXAMPLE))
	assert found.words == ['-x---', '--x', '--', '-x', '----', 'x---', '----']
	assert found.is_x and found.is_division


ANSWERS = Path("examples/answers.json")
answers = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}


@pytest.mark.parametrize("photo, words", answers.items(), ids=[p.split("/")[0] for p in answers])
def test_examples_read_from_photo(photo, words):
	"""Every example photo: the right puzzle, the right solution (and, with the letter
	templates built from these examples, the exact words)."""
	from web import extract
	found = extract.extract(extract.prepare(Image.open(Path("examples") / photo)))
	assert render.solve_layout(found.words).solution == render.solve_layout(words).solution
	assert found.words == words


def test_api_automatic_photo():
	with open(EXAMPLE, "rb") as f:
		response = client.post("/api/solve", files={"photo": ("p.jpg", f, "image/jpeg")})
	assert response.status_code == 200, response.text
	body = response.json()
	assert body["solution"] == ['43818', '583', '75', '93', '4081', '3008', '2915']
	assert body["missing"] == 6
	assert body["words"][0] == '-x---'
