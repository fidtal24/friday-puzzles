import json
from pathlib import Path

import pytest

from crossword.clue_memory import ClueMemory, FileBackend, normalize_answer, normalize_clue
from crossword.extract import CrosswordError, find_grid
from crossword.grid import black_pattern, slots, word
from crossword.solve import best_fill, solve

ROOT = Path(__file__).resolve().parent.parent / "examples" / "regularCrossword"
KEY = json.loads((ROOT / "answers.json").read_text(encoding="utf-8"))
WEEK2 = "week2/WhatsApp Image 2026-12-18 at 07.11.15.jpeg"
WEEK1 = "week1/WhatsApp Image 2026-12-11 at 08.01.49.jpeg"


def week2():
	entry = KEY[WEEK2]
	clues = {d: {int(n): c for n, c in entry["clues"][d].items()} for d in ("across", "down")}
	return entry["grid"], clues


# --- grid geometry ---

def test_week2_numbers_and_slots_match_the_printed_clues():
	grid, clues = week2()
	found = slots(grid)
	assert max(s.number for s in found) == 47
	assert {(s.direction, s.number) for s in found} == {(d, n) for d in clues for n in clues[d]}


def test_across_words_read_right_to_left():
	grid, _ = week2()
	by_id = {(s.direction, s.number): s for s in slots(grid)}
	assert word(grid, by_id[("across", 1)]) == "אבק"
	assert word(grid, by_id[("across", 39)]) == "פסגתזאב"
	assert word(grid, by_id[("down", 7)]) == "בוריספסטרנק"


# --- grid from the photo ---

@pytest.mark.parametrize("photo,size,last", [(WEEK1, (13, 15), 74), (WEEK2, (11, 13), 47)])
def test_grid_is_read_from_the_photo(photo, size, last):
	grid = find_grid(ROOT / photo)
	assert grid.size == size
	assert max(s.number for s in slots(grid.rows)) == last


def test_photo_black_cells_match_the_answer_key():
	assert find_grid(ROOT / WEEK2).rows == black_pattern(KEY[WEEK2]["grid"])


def test_a_page_without_a_crossword_is_refused():
	sudoku = Path(__file__).resolve().parent.parent / "examples" / "sudoku" / "week1"
	photo = next(p for p in sudoku.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
	with pytest.raises(CrosswordError):
		find_grid(photo)


# --- clue memory ---

def test_clue_spellings_match():
	assert normalize_clue("מילת־קריאה לצער") == normalize_clue('מילת-קריאה  לצער.')
	assert normalize_clue("סופר (1890–1960) (2)") == normalize_clue("סופר (1960-1890) (2)")
	assert normalize_clue("שכונה בצפון ירושלים (2)") != normalize_clue("שכונה בצפון ירושלים")


def test_answers_drop_final_letters_and_spaces():
	assert normalize_answer("פסגת זאב") == "פסגתזאב"
	assert normalize_answer("מלךְ") == "מלכ"
	assert normalize_answer("עשרה בטבת") == "עשרהבטבת"


def test_memory_keeps_every_answer_per_clue_and_length(tmp_path):
	memory = ClueMemory(FileBackend(tmp_path / "m.json"))
	memory.learn([("אות באלפבית האנגלי", "סי"), ("אות באלפבית האנגלי", "די"), ("אות באלפבית האנגלי", "סי"),
				  ("אות באלפבית האנגלי", "אקס"), ("כעס", "זעם")])
	found = memory.lookup([("אות באלפבית האנגלי", 2), ("אות באלפבית האנגלי", 3), ("כעס", 3), ("כעס", 2)])
	assert found[("אות באלפבית האנגלי", 2)] == ["סי", "די"]  # most frequent first
	assert found[("אות באלפבית האנגלי", 3)] == ["אקס"]
	assert found[("כעס", 3)] == ["זעמ"]  # stored as written in the grid: no final letters
	assert found[("כעס", 2)] == []


# --- solving ---

def fake_gemini(answers, extra=None):
	"""Suggests the key's answer (and some wrong ones) for each slot asked."""
	calls = []

	def suggest(requests):
		calls.append(requests)
		out = {}
		for r in requests:
			right = answers[r["id"]]
			out[r["id"]] = (extra or {}).get(r["id"], []) + [right]
		return out

	suggest.calls = calls
	return suggest


def key_answers(grid):
	return {f"{s.direction} {s.number}": word(grid, s) for s in slots(grid)}


def test_crossings_pick_the_right_answer_among_wrong_ones():
	grid, clues = week2()
	answers = key_answers(grid)
	# the two English-letter clues get each other's answer first; only the crossings tell them apart
	suggest = fake_gemini(answers, {"across 15": ["די", "בי"], "across 17": ["סי", "אי"]})
	result = solve(black_pattern(grid), clues, suggest)
	assert result.complete
	assert result.rows == grid


def test_memory_answers_skip_gemini(tmp_path):
	grid, clues = week2()
	answers = key_answers(grid)
	memory = ClueMemory(FileBackend(tmp_path / "m.json"))
	memory.learn((clues[d][n], answers[f"{d} {n}"]) for d in clues for n in clues[d])
	suggest = fake_gemini(answers)
	result = solve(black_pattern(grid), clues, suggest, memory=memory)
	assert result.rows == grid
	assert suggest.calls == []


def test_a_slot_without_a_fitting_answer_is_asked_again_with_its_pattern():
	grid, clues = week2()
	answers = key_answers(grid)
	asked = []

	def suggest(requests):
		asked.extend(requests)
		# the first time, across 1 gets only a wrong answer
		return {r["id"]: (["זזז"] if r["id"] == "across 1" and len(asked) <= len(requests) else [answers[r["id"]]])
				for r in requests}

	result = solve(black_pattern(grid), clues, suggest)
	assert result.rows == grid
	again = [r for r in asked if r["id"] == "across 1"][-1]
	assert again["pattern"] == "א?ק"  # its first and last letters come from the down words


def test_best_fill_leaves_a_slot_empty_rather_than_contradict():
	grid = ["...", ".#.", "..."]
	found = slots(grid)
	cands = [{"אבג": 1.0} if s.direction == "across" and s.number == 1 else {} for s in found]
	cands[[i for i, s in enumerate(found) if s.direction == "down" and s.number == 1][0]] = {"זזז": 1.0}
	choice = best_fill(found, cands, 1.0)
	assert sum(c is not None for c in choice) == 1  # they cross at their first letter: only one fits


def test_a_bent_page_is_read_cell_by_cell():
	# 13 Nov: the paper curves, so the lines are not evenly spaced across the photo
	grid = find_grid(ROOT / "archive" / "2026-11-13" / "unsolved.jpg")
	assert grid.size == (11, 13)
	assert grid.rows[:2] == ["....#.#....", "#..#...#..#"]
	assert max(s.number for s in slots(grid.rows)) == 51


# --- the app ---

def test_api_solves_a_crossword_photo(monkeypatch, tmp_path):
	from fastapi.testclient import TestClient
	from crossword import gemini
	from web.app import app

	grid, clues = week2()
	answers = key_answers(grid)
	monkeypatch.setattr(gemini, "read_clues", lambda image: clues)
	monkeypatch.setattr(gemini, "suggest", lambda requests: {r["id"]: [answers[r["id"]]] for r in requests})
	monkeypatch.setenv("CLUE_MEMORY_FILE", str(tmp_path / "memory.json"))
	monkeypatch.delenv("K_SERVICE", raising=False)
	with TestClient(app) as client:
		res = client.post("/api/solve", files={"photo": ("p.jpg", (ROOT / WEEK2).read_bytes(), "image/jpeg")})
	assert res.status_code == 200, res.text
	puzzles = res.json()["puzzles"]
	assert [p["kind"] for p in puzzles] == ["תשבץ"]  # and nothing else on this page
	assert puzzles[0]["note"] is None
	assert "מאוזן 39: פסגתזאב" in puzzles[0]["solution"]
	assert puzzles[0]["image"].startswith("data:image/jpeg;base64,")
	# a fully solved grid teaches the memory its clues
	memory = ClueMemory(FileBackend(tmp_path / "memory.json"))
	assert memory.lookup([("שכונה בצפון ירושלים (2)", 7)])[("שכונה בצפון ירושלים (2)", 7)] == ["פסגתזאב"]


def test_api_says_when_gemini_is_out_of_quota(monkeypatch, tmp_path):
	from fastapi.testclient import TestClient
	from crossword import gemini
	from web.app import app

	def out_of_quota(image):
		raise gemini.GeminiError("the free Gemini quota for today is used up")

	monkeypatch.setattr(gemini, "read_clues", out_of_quota)
	monkeypatch.setenv("CLUE_MEMORY_FILE", str(tmp_path / "memory.json"))
	with TestClient(app) as client:
		res = client.post("/api/solve", files={"photo": ("p.jpg", (ROOT / WEEK2).read_bytes(), "image/jpeg")})
	assert res.status_code == 200, res.text
	crossword = res.json()["puzzles"][0]
	assert crossword["kind"] == "תשבץ"
	assert "מכסה" in crossword["note"]
