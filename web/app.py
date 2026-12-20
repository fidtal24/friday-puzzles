"""Friday Puzzles (חידות שישי): upload photos of the Friday newspaper's puzzles (letters and
numbers, the sudoku page, the crossword) and get each one back solved in handwriting. Every photo is checked
for every kind of puzzle, so several puzzles can be uploaded together.

Run locally:  uvicorn web.app:app --reload     (from the project root)
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures as futures
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from crossword import gemini, pipeline as crossword
from web import extract, render, sudoku_extract

STATIC = Path(__file__).parent / "static"
MAX_WORDS = 15
MAX_WORD_LEN = 12
MAX_PHOTO_BYTES = 15 * 1024 * 1024
SOLVE_TIMEOUT = 20  # seconds
CROSSWORD_TIMEOUT = 600  # Gemini reads and solves the clues: minutes, not seconds

app = FastAPI(title="Friday Puzzles")
# The solver is CPU bound: run it in worker processes, so a slow puzzle can't freeze the server.
pool = futures.ProcessPoolExecutor(max_workers=2)


def parse_words(text: str) -> list[str]:
	words = [line.strip().replace(" ", "") for line in text.splitlines()]
	words = [w for w in words if w]
	if len(words) < 4:
		raise HTTPException(400, "Please type at least 4 rows (one number per row).")
	if len(words) > MAX_WORDS or any(len(w) > MAX_WORD_LEN for w in words):
		raise HTTPException(400, "This doesn't look like one of the newspaper's puzzles.")
	return words


def parse_crop(text: Optional[str]) -> Optional[tuple[float, float, float, float]]:
	if not text:
		return None
	try:
		values = tuple(float(v) for v in text.split(","))
	except ValueError:
		raise HTTPException(400, "Bad crop rectangle.")
	if len(values) != 4:
		raise HTTPException(400, "Bad crop rectangle.")
	return values


def _solve_layout(words: list[str]) -> render.Layout:
	return render.solve_layout(words)


@app.get("/")
def index():
	return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def health():
	return {"ok": True}


def _solve_sudoku(data: bytes):
	"""Photo of a sudoku page: (page, solved grids), or None if there is no sudoku in it."""
	image = extract.prepare(render.load_photo(data))
	if not sudoku_extract.find_grids(image):
		return None
	return image, sudoku_extract.extract(image)


def _find_crossword(data: bytes):
	"""The crossword grid in the photo, or None."""
	return crossword.find(render.load_photo(data))


def _solve_crossword(data: bytes, grid, ink: str) -> dict:
	"""Runs in a thread (it mostly waits for Gemini), so the server keeps serving meanwhile."""
	image = render.load_photo(data)
	puzzle = {"kind": "תשבץ", "name": "Crossword", "words": None, "missing": None}
	try:
		result = crossword.solve_photo(image, grid, crossword.memory_or_none())
	except gemini.GeminiError as error:
		return {**puzzle, "solution": [], "note": crossword.failure_note(error),
				"image": render.to_jpeg(image.convert("RGB"))}
	note = None
	if result.unsolved:
		note = (f"{len(result.unsolved)} הגדרות לא נפתרו – המשבצות שלהן נשארו ריקות: "
				+ ", ".join(f"{crossword.HEBREW_DIRECTION[s.split()[0]]} {s.split()[1]}" for s in result.unsolved))
	solved = render.render_crossword(image, grid, result.rows, ink=ink)
	return {**puzzle, "solution": crossword.solution_lines(result), "note": note, "image": render.to_jpeg(solved)}


def _solve_extraction(data: bytes, words: Optional[list[str]]):
	"""Photo without a marked rectangle: find the symbols, read the words, solve."""
	image = extract.prepare(render.load_photo(data))
	found = extract.extract(image)
	if words is None:
		words = found.words
	elif [len(w) for w in words] != [len(w) for w in found.words]:
		raise ValueError("The typed rows don't match the photo (found: "
						 + " / ".join(found.words) + ").")
	layout = render.solve_layout(words)
	return image, found, words, layout


@app.post("/api/solve")
async def solve(
	words: Optional[str] = Form(None),
	photo: Optional[UploadFile] = File(None),
	crop: Optional[str] = Form(None),
	ink: str = Form("black"),
	position: str = Form("corner"),
):
	word_list = parse_words(words) if words and words.strip() else None
	crop_box = parse_crop(crop)
	data = None
	if photo is not None and photo.filename:
		data = await photo.read()
		if len(data) > MAX_PHOTO_BYTES:
			raise HTTPException(413, "The photo is too big (15MB max).")

	if data is None and word_list is None:
		raise HTTPException(400, "Upload a photo or type the letters.")
	if crop_box is not None and word_list is None:
		raise HTTPException(400, "With a marked rectangle, please type the letters too.")

	def run(fn, *args):
		try:
			return pool.submit(fn, *args).result(timeout=SOLVE_TIMEOUT)
		except futures.TimeoutError:
			raise HTTPException(408, "Solving took too long - please check the letters.")
		except ValueError as error:  # includes "couldn't read the photo" messages
			raise HTTPException(422, str(error))
		except Exception:
			raise HTTPException(400, "Couldn't read this puzzle - please check the letters.")

	def image_url(encoded: bytes, mime: str = "image/jpeg") -> str:
		return f"data:{mime};base64," + base64.b64encode(encoded).decode()

	def letters_result(layout, word_list, url):
		return {"kind": "אותיות ומספרים", "name": layout.name, "words": word_list,
				"solution": layout.solution, "missing": layout.missing, "image": url, "note": None}

	def answer(puzzles: list[dict]) -> dict:
		# every puzzle found, plus the first one's fields at the top level
		return {**puzzles[0], "puzzles": puzzles}

	if data is not None and crop_box is None and word_list is None:
		# Any of the puzzles the app knows may be in the photo (a whole newspaper page can hold
		# several): look for each kind and solve every one that is found.
		puzzles = []
		grid = run(_find_crossword, data)
		if grid is not None:
			try:
				found = await asyncio.wait_for(asyncio.to_thread(_solve_crossword, data, grid, ink),
											   CROSSWORD_TIMEOUT)
			except asyncio.TimeoutError:
				raise HTTPException(408, "פתרון התשבץ לקח יותר מדי זמן – אפשר לנסות שוב.")
			found["image"] = image_url(found["image"])
			puzzles.append(found)
		found_sudoku = run(_solve_sudoku, data)
		if found_sudoku is not None:
			image, grids = found_sudoku
			puzzles.append({
				"kind": "סודוקו",
				"name": "Sudoku",
				"words": None,
				"solution": [("diagonal: " if g.diagonal else "classic: ")
							 + " ".join("".join(map(str, g.solution[r * 9:r * 9 + 9])) for r in range(9))
							 for g in grids],
				"missing": None,
				"image": image_url(render.to_jpeg(render.render_sudoku(image, grids, ink=ink))),
				# the newspaper's page has 4: say so if some weren't found
				"note": None if len(grids) >= 4 else
				f"Only {len(grids)} of the 4 sudokus were found in the photo.",
			})
		try:
			image, found, words_read, layout = run(_solve_extraction, data, None)
			result = render.render_extraction(image, found, layout.solution, layout.missing, ink=ink)
			puzzles.append(letters_result(layout, words_read, image_url(render.to_jpeg(result))))
		except HTTPException:
			if not puzzles:
				raise  # nothing found at all: the letters reader's message says what went wrong
		return answer(puzzles)

	if data is not None and crop_box is None:
		# automatic: find the puzzle and its symbols in the photo
		image, found, word_list, layout = run(_solve_extraction, data, word_list)
		result = render.render_extraction(image, found, layout.solution, layout.missing, ink=ink)
		encoded, mime = render.to_jpeg(result), "image/jpeg"
	elif data is not None:
		layout = run(_solve_layout, word_list)
		try:
			image = render.load_photo(data)
			result = render.render_photo(image, crop_box, layout, ink=ink, position=position)
		except ValueError as error:
			raise HTTPException(400, str(error))
		except Exception:
			raise HTTPException(400, "Couldn't open the photo.")
		encoded, mime = render.to_jpeg(result), "image/jpeg"
	else:
		layout = run(_solve_layout, word_list)
		result = render.render_paper(layout, ink=ink)
		encoded, mime = render.to_png(result), "image/png"

	return answer([letters_result(layout, word_list, image_url(encoded, mime))])
