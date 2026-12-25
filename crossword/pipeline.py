"""Photo in, solved crossword out: grid from the photo, clues read by Gemini, answers from the
clue memory and Gemini, fitted together through the crossings. A fully solved grid teaches the
clue memory its clues.
"""
from __future__ import annotations

import logging
from typing import Optional

from PIL import Image

from crossword import gemini
from crossword.clue_memory import ClueMemory, default_memory
from crossword.extract import CrosswordError, Grid, find_grid
from crossword.solve import Result, solve

log = logging.getLogger(__name__)

HEBREW_DIRECTION = {"across": "מאוזן", "down": "מאונך"}


def find(image: Image.Image) -> Optional[Grid]:
	"""The crossword grid in the photo, or None if there isn't one. Quick (no AI)."""
	try:
		return find_grid(image)
	except CrosswordError:
		return None


def memory_or_none() -> Optional[ClueMemory]:
	try:
		return default_memory()
	except Exception:  # no database reachable: solve without the memory
		log.exception("clue memory unavailable")
		return None


TOTAL = 9 * 60  # seconds for everything, reading the clues included (the app allows 10 minutes)
LAST_ROUND = 60  # no new answer round starts with less than this left


def solve_photo(image: Image.Image, grid: Grid, memory: Optional[ClueMemory] = None) -> Result:
	from crossword.grid import slots
	numbers = {d: [s.number for s in slots(grid.rows) if s.direction == d] for d in ("across", "down")}
	with gemini.time_limit(TOTAL):
		clues = gemini.read_clues(image, numbers)
		if not clues["across"] and not clues["down"]:
			raise gemini.GeminiError("no clues could be read from the photo")
		budget = max(1.0, gemini.seconds_left() - LAST_ROUND)
		result = solve(grid.rows, clues, gemini.suggest, memory=memory, check=gemini.check, budget=budget)
	if result.verified and memory is not None:  # complete, and every answer checked against its clue
		try:
			memory.learn((result.clues[sid], answer) for sid, answer in result.words.items() if result.clues.get(sid))
		except Exception:
			log.exception("couldn't update the clue memory")
	return result


def solution_lines(result: Result) -> list[str]:
	"""'מאוזן 1: אבק' for every solved word, across first, by number."""
	def key(sid):
		direction, number = sid.split()
		return direction != "across", int(number)

	return [f"{HEBREW_DIRECTION[sid.split()[0]]} {sid.split()[1]}: {answer}"
			for sid, answer in sorted(result.words.items(), key=lambda kv: key(kv[0]))]


def failure_note(error: Exception) -> str:
	text = str(error)
	if "quota" in text:
		return "התשבץ נמצא, אבל המכסה היומית החינמית של Gemini נגמרה – אפשר לנסות שוב מחר."
	if "GEMINI_API_KEY" in text:
		return "התשבץ נמצא, אבל לא מוגדר מפתח Gemini בשרת."
	if isinstance(error, gemini.TimeUp):
		return "התשבץ נמצא, אבל Gemini איטי מדי כרגע ולא הספיק לקרוא את ההגדרות – אפשר לנסות שוב מאוחר יותר."
	if "no clues" in text:
		return "התשבץ נמצא, אבל לא הצלחתי לקרוא את ההגדרות. כדאי לצלם שוב, ישר ובאור טוב."
	return "התשבץ נמצא, אבל Gemini לא זמין כרגע – אפשר לנסות שוב מאוחר יותר."
