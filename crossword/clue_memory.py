"""Memory of solved crossword clues: (clue, number of cells) -> answers seen, with counts.

Clues repeat from week to week, but one clue can have several answers ("אות באלפבית האנגלי" is
סי in one slot and די in another), so the memory gives candidates and the grid's crossings pick.
Only fully solved grids are learned from, so a wrong guess is never remembered.

Where it lives: Firestore (the app's Google project) when it is reachable, otherwise a JSON file
(local runs and tests). Answers are stored as they sit in the grid: no spaces, no final letters.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable, Optional, Protocol

COLLECTION = "clue_memory"

# final letters -> regular (the user writes regular forms in the grid)
FINALS = str.maketrans("ךםןףץ", "כמנפצ")
NIQQUD = re.compile(r"[\u0591-\u05C7]")
WORD_COUNT = re.compile(r"\((\d+)\)")
YEARS = re.compile(r"(\d{3,4})\s*[-–—־]\s*(\d{3,4})")
# everything that isn't a letter or a digit becomes a space (quotes, geresh, maqaf, dots...)
NOT_WORD = re.compile(r"[^\w]+")


def normalize_clue(clue: str) -> str:
	"""The clue as a lookup key: no punctuation, quote styles, hyphens or niqqud; one space
	between words. A "(2)" word count stays as part of the key ("#2")."""
	counts = WORD_COUNT.findall(clue)
	text = WORD_COUNT.sub(" ", clue)
	# years written either way round in a right-to-left line: (1749–1832) and (1832-1749)
	text = YEARS.sub(lambda m: "{}-{}".format(*sorted(m.groups())), text)
	text = text.replace("\u05be", " ")  # maqaf (Hebrew hyphen) separates words, like "-"
	text = NIQQUD.sub("", text)
	text = NOT_WORD.sub(" ", text.replace("_", " "))
	text = " ".join(text.split())
	if counts:
		text += " #" + counts[-1]
	return text


def normalize_answer(answer: str) -> str:
	"""As written in the grid: letters only, no spaces, regular forms instead of final ones."""
	return "".join(ch for ch in answer.translate(FINALS) if "\u05d0" <= ch <= "\u05ea")


def key_of(clue: str, length: int) -> str:
	return f"{normalize_clue(clue)}|{length}"


def doc_id(key: str) -> str:
	# Firestore ids can't hold "/" and must stay short: a hash, the key is kept in the document
	return hashlib.sha1(key.encode("utf-8")).hexdigest()


class Backend(Protocol):
	def get(self, keys: list[str]) -> dict[str, dict[str, int]]: ...

	def add(self, entries: dict[str, dict[str, int]]) -> None: ...


class FileBackend:
	"""A JSON file: {key: {answer: count}}."""

	def __init__(self, path: Path):
		self.path = Path(path)

	def _load(self) -> dict:
		if self.path.exists():
			return json.loads(self.path.read_text(encoding="utf-8"))
		return {}

	def get(self, keys):
		data = self._load()
		return {k: dict(data[k]) for k in keys if k in data}

	def add(self, entries):
		data = self._load()
		for key, answers in entries.items():
			slot = data.setdefault(key, {})
			for answer, count in answers.items():
				slot[answer] = slot.get(answer, 0) + count
		self.path.parent.mkdir(parents=True, exist_ok=True)
		self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")


class FirestoreBackend:
	"""One document per (clue, length): {key, clue, length, answers: {answer: count}}."""

	def __init__(self, client=None):
		if client is None:
			from google.cloud import firestore
			client = firestore.Client()
		self.client = client
		self.collection = client.collection(COLLECTION)

	def get(self, keys):
		if not keys:
			return {}
		refs = {doc_id(k): k for k in keys}
		found = {}
		for snapshot in self.client.get_all([self.collection.document(i) for i in refs]):
			if snapshot.exists:
				found[refs[snapshot.id]] = dict(snapshot.to_dict().get("answers", {}))
		return found

	def add(self, entries):
		from google.cloud import firestore
		batch = self.client.batch()
		pending = 0
		for key, answers in entries.items():
			clue, length = key.rsplit("|", 1)
			batch.set(self.collection.document(doc_id(key)), {
				"key": key, "clue": clue, "length": int(length),
				"answers": {a: firestore.Increment(c) for a, c in answers.items()},
			}, merge=True)
			pending += 1
			if pending == 400:  # Firestore allows 500 writes per batch
				batch.commit()
				batch, pending = self.client.batch(), 0
		if pending:
			batch.commit()


class ClueMemory:
	def __init__(self, backend: Backend):
		self.backend = backend

	def lookup(self, slots: Iterable[tuple[str, int]]) -> dict[tuple[str, int], list[str]]:
		"""For each (clue, length): the answers seen, most frequent first (empty if unknown)."""
		slots = list(slots)
		found = self.backend.get(sorted({key_of(c, n) for c, n in slots}))
		result = {}
		for clue, length in slots:
			answers = found.get(key_of(clue, length), {})
			result[(clue, length)] = [a for a, _ in sorted(answers.items(), key=lambda x: (-x[1], x[0]))
									  if len(a) == length]
		return result

	def learn(self, pairs: Iterable[tuple[str, str]]) -> int:
		"""Remembers (clue, answer) pairs from a fully solved grid. Returns how many."""
		entries: dict[str, dict[str, int]] = {}
		for clue, answer in pairs:
			answer = normalize_answer(answer)
			if not answer or not normalize_clue(clue):
				continue
			slot = entries.setdefault(key_of(clue, len(answer)), {})
			slot[answer] = slot.get(answer, 0) + 1
		if entries:
			self.backend.add(entries)
		return sum(sum(v.values()) for v in entries.values())


LOCAL_FILE = Path(__file__).with_name("clue_memory.local.json")


def default_memory() -> ClueMemory:
	"""Firestore when the app runs on Google Cloud (or CLUE_MEMORY=firestore), else a local file."""
	where = os.environ.get("CLUE_MEMORY") or ("firestore" if os.environ.get("K_SERVICE") else "file")
	if where == "firestore":
		return ClueMemory(FirestoreBackend())
	return ClueMemory(FileBackend(Path(os.environ.get("CLUE_MEMORY_FILE", LOCAL_FILE))))


def lookup_one(memory: ClueMemory, clue: str, length: int) -> list[str]:
	return memory.lookup([(clue, length)])[(clue, length)]


def seed_pairs() -> list[tuple[str, str]]:
	"""Clue families with a fixed set of answers, so a first-time slot is still covered."""
	from crossword.families import FAMILIES
	return [(clue, answer) for clue, answers in FAMILIES.items() for answer in answers]


def optional(memory: Optional[ClueMemory]) -> ClueMemory:
	return memory if memory is not None else default_memory()
