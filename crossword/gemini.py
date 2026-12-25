"""Gemini (Google AI, free tier) for the crossword: reads the clues off the photo and suggests
answers. The key is GEMINI_API_KEY, from the environment or the project's gitignored .env.
"""
from __future__ import annotations

import contextlib
import contextvars
import io
import json
import os
import time
from pathlib import Path

from PIL import Image, ImageOps

from crossword.clue_memory import normalize_answer

# 3.7 first (the user's choice); then others, each with its own free daily quota (20 requests a
# model a day on the free tier). Reading the clues needs the best readers only.
MODELS = ["gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash"]
READ_MODELS = ["gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.6-flash"]
_exhausted: dict = {}  # model -> when its daily quota resets (time.time())
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class GeminiError(RuntimeError):
	pass


class TimeUp(GeminiError, TimeoutError):
	"""The time given to the whole job (time_limit) is used up."""


CALL_SECONDS = 200  # one answer can hang for many minutes: give up on it and ask the next model
_deadline: contextvars.ContextVar = contextvars.ContextVar("gemini_deadline", default=None)


@contextlib.contextmanager
def time_limit(seconds: float):
	"""Every Gemini call inside finishes by then (a call that would run past it is cut short)."""
	token = _deadline.set(time.monotonic() + seconds)
	try:
		yield
	finally:
		_deadline.reset(token)


def _timeouts() -> tuple:
	"""The HTTP library's time-out and connection errors (google-genai uses httpx or its fork httpx2)."""
	found = []
	for name in ("httpx", "httpx2"):
		try:
			module = __import__(name)
		except ImportError:
			continue
		found += [module.TimeoutException, module.ConnectError]
	return tuple(found)


def seconds_left() -> float | None:
	deadline = _deadline.get()
	return None if deadline is None else deadline - time.monotonic()


def api_key() -> str | None:
	key = os.environ.get("GEMINI_API_KEY")
	if not key and ENV_FILE.exists():
		for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
			name, _, value = line.partition("=")
			if name.strip() == "GEMINI_API_KEY":
				key = value.strip().strip("'\"")
	return key or None


_client = None


def client():
	global _client
	if _client is None:
		key = api_key()
		if not key:
			raise GeminiError("GEMINI_API_KEY is not set")
		from google import genai
		_client = genai.Client(api_key=key)
	return _client


def generate_json(contents, models=MODELS, attempts=3):
	"""Asks the first model that answers; busy (503) and quota (429) errors move on to the next
	model, then wait and go round again."""
	from google.genai import errors, types
	last = None
	for attempt in range(attempts):
		for model in models:
			if _exhausted.get(model, 0) > time.time():
				continue
			left = seconds_left()
			if left is not None and left < 10:
				raise TimeUp("out of time")
			wait = CALL_SECONDS if left is None else min(CALL_SECONDS, left)
			config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0,
												 http_options=types.HttpOptions(timeout=int(wait * 1000)))
			try:
				response = client().models.generate_content(model=model, contents=contents, config=config)
				return json.loads(response.text)
			except _timeouts() as e:  # no answer in time (or no connection): the next model
				last = e
			except errors.APIError as e:
				if e.code not in (429, 500, 503, 504):
					raise GeminiError(f"{model}: {e.code} {e.message}") from e
				if e.code == 429 and "PerDay" in str(e):
					_exhausted[model] = time.time() + 3600  # try again in an hour, not before
				last = e
			except json.JSONDecodeError as e:
				last = e
		if all(_exhausted.get(m, 0) > time.time() for m in models):
			raise GeminiError("the free Gemini quota for today is used up")
		left = seconds_left()
		if left is not None and left < 5 * (attempt + 1) + 10:
			raise TimeUp("out of time")
		time.sleep(5 * (attempt + 1))
	raise GeminiError(f"Gemini is unavailable right now: {last}")


def jpeg_part(image: Image.Image):
	from google.genai import types
	buffer = io.BytesIO()
	ImageOps.exif_transpose(image).convert("RGB").save(buffer, "JPEG", quality=95)
	return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg")


READ_CLUES = """This photo shows a Hebrew newspaper crossword. Transcribe ALL its clues exactly as printed.
The clue text is in two blocks: "מאוזן:" (across) and "מאונך:" (down). Each clue starts with its number followed by ")".
Keep the clue wording exactly, including word counts like (2) and quotes. Ignore any handwriting or lines drawn over the text.
Return JSON: {"across": {"<number>": "<clue>"}, "down": {"<number>": "<clue>"}}"""


def _clean_clues(data) -> dict:
	clues = {}
	for direction in ("across", "down"):
		clues[direction] = {}
		for number, clue in ((data or {}).get(direction) or {}).items():
			digits = "".join(ch for ch in str(number) if ch.isdigit())
			if digits and isinstance(clue, str) and clue.strip():
				clues[direction][int(digits)] = clue.strip()
	return clues


def read_clues(image: Image.Image, expected: dict | None = None) -> dict:
	"""{"across": {number: clue}, "down": {number: clue}} with int numbers.
	expected: {"across": [numbers], "down": [numbers]} from the grid. Gemini is told them (so a
	skipped clue can't shift the rest), and a reading that doesn't match is read again by the next
	model; the best reading is kept."""
	prompt = READ_CLUES
	if expected:
		prompt += ("\nThe grid has exactly these clue numbers - one clue for each:\n"
				   f"across (מאוזן): {', '.join(map(str, sorted(expected['across'])))}\n"
				   f"down (מאונך): {', '.join(map(str, sorted(expected['down'])))}")
	part = jpeg_part(image)
	best, best_misses = None, None
	for i in range(len(READ_MODELS)):
		models = READ_MODELS[i:] + READ_MODELS[:i]
		try:
			clues = _clean_clues(generate_json([part, prompt], models=models))
		except GeminiError:
			if best is not None:
				break  # including when time is up: the best reading so far
			raise
		if not expected:
			return clues
		misses = sum(len(set(expected[d]) ^ set(clues[d])) for d in ("across", "down"))
		if best is None or misses < best_misses:
			best, best_misses = clues, misses
		if misses == 0:
			break
	return {d: {n: c for n, c in best[d].items() if n in set(expected[d])} for d in ("across", "down")}


SUGGEST = """You are solving a Hebrew crossword (תשבץ). For each clue below, suggest up to {n} answers, most likely first.
Rules for every answer:
- Hebrew, exactly the given number of letters, written as it would be filled into the grid:
  no spaces (a multi-word answer is written joined), no punctuation, no niqqud, and NO final letter forms (write כ מ נ פ צ, never ך ם ן ף ץ).
- Use the usual crossword spelling (כתיב מלא).
- "pattern" shows letters already known from crossing words, from the first letter to the last; "?" is unknown. Answers must fit it.
- "(2)" in a clue means the answer is two words.
- "not" lists answers already found wrong for that clue: don't suggest them again.
Clues (JSON):
{clues}
Return JSON: {{"<id>": ["answer1", "answer2", ...], ...}} with the same ids."""


def suggest(requests: list[dict], n: int = 6, chunk: int = 100) -> dict[str, list[str]]:
	"""requests: [{"id", "clue", "length", "pattern"}]. Returns id -> answers (cleaned, right length)."""
	found = {}
	for start in range(0, len(requests), chunk):
		part = requests[start:start + chunk]
		payload = json.dumps([{"id": r["id"], "clue": r["clue"], "letters": r["length"], "pattern": r["pattern"],
							   **({"not": r["not"]} if r.get("not") else {})} for r in part], ensure_ascii=False, indent=0)
		data = generate_json([SUGGEST.format(n=n, clues=payload)])
		for r in part:
			answers = data.get(r["id"]) or []
			clean = []
			for a in answers if isinstance(answers, list) else []:
				a = normalize_answer(str(a))
				if len(a) == r["length"] and a not in clean:
					clean.append(a)
			found[r["id"]] = clean
	return found


CHECK = """You are checking a solved Hebrew crossword (תשבץ). For each clue below, decide whether the answer is a correct
answer to the clue. Answers are written as in the grid: no spaces between words, no final letter forms (כ מ נ פ צ
instead of ך ם ן ף ץ), usual crossword spelling - do not count those as mistakes.
Flag an answer only if it does not answer the clue (wrong word, wrong name, wrong fact).
Clues and answers (JSON):
{pairs}
Return JSON: {{"wrong": ["<id>", ...]}} (an empty list if all are correct)."""


def check(pairs: list[dict]) -> set[str]:
	"""pairs: [{"id", "clue", "answer"}]. Returns the ids whose answer doesn't fit its clue."""
	if not pairs:
		return set()
	payload = json.dumps(pairs, ensure_ascii=False, indent=0)
	data = generate_json([CHECK.format(pairs=payload)])
	wrong = data.get("wrong") if isinstance(data, dict) else None
	ids = {p["id"] for p in pairs}
	return {str(i) for i in (wrong or []) if str(i) in ids}
