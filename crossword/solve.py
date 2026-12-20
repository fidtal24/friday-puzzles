"""Fills the crossword from candidate answers: every slot takes one of its candidates (or stays
empty), crossing words must agree on their shared letter, and the fill with the most supported
letters wins. Candidates come from the clue memory and from Gemini; slots left empty are asked
again with the letters their crossings now give, and the whole grid is re-fitted, a few rounds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from crossword.clue_memory import ClueMemory
from crossword.grid import Slot, slots as grid_slots

Suggest = Callable[[list], dict]  # [{"id", "clue", "length", "pattern"}] -> {id: [answers]}

MEMORY_WEIGHT = 2.0  # an answer this clue had before, in a fully solved grid


def slot_id(slot: Slot) -> str:
	return f"{slot.direction} {slot.number}"


@dataclass
class Result:
	rows: list  # grid rows (right to left): a letter, '#' for black, '.' for a cell left empty
	words: dict  # slot id -> answer
	unsolved: list  # slot ids left empty
	clues: dict = field(default_factory=dict)  # slot id -> clue
	rounds: int = 0

	@property
	def complete(self) -> bool:
		return not self.unsolved


def best_fill(slots: list[Slot], candidates: list[dict], time_limit: float = 4.0) -> list[Optional[str]]:
	"""candidates[i]: answer -> weight. Branch and bound over slots, most constrained first."""
	letters: dict = {}  # cell -> [letter, how many placed words use it]
	choice: list = [None] * len(slots)
	decided = [False] * len(slots)
	value = lambda answer, w: len(answer) * (1.0 + w)
	options = [sorted(c.items(), key=lambda kv: -value(*kv)) for c in candidates]
	best = {"score": -1.0, "choice": list(choice)}
	deadline = time.monotonic() + time_limit

	def fits(i, answer):
		for (cell, ch) in zip(slots[i].cells, answer):
			placed = letters.get(cell)
			if placed and placed[0] != ch:
				return False
		return True

	def place(i, answer):
		for cell, ch in zip(slots[i].cells, answer):
			placed = letters.setdefault(cell, [ch, 0])
			placed[1] += 1

	def remove(i, answer):
		for cell in slots[i].cells:
			placed = letters[cell]
			placed[1] -= 1
			if not placed[1]:
				del letters[cell]

	def search(score):
		if time.monotonic() > deadline:
			return
		pick, pick_options, bound = None, None, score
		for i in range(len(slots)):
			if decided[i]:
				continue
			fitting = [(a, w) for a, w in options[i] if fits(i, a)]
			if fitting:
				bound += value(*fitting[0])
			if pick is None or len(fitting) < len(pick_options):
				pick, pick_options = i, fitting
		if bound <= best["score"]:
			return
		if pick is None:
			best["score"], best["choice"] = score, list(choice)
			return
		decided[pick] = True
		for answer, w in pick_options:
			choice[pick] = answer
			place(pick, answer)
			search(score + value(answer, w))
			remove(pick, answer)
		choice[pick] = None
		search(score)
		decided[pick] = False

	search(0.0)
	return best["choice"]


def pattern(slot: Slot, letters: dict) -> str:
	return "".join(letters.get(cell, "?") for cell in slot.cells)


def solve(rows: list[str], clues: dict, suggest: Suggest, memory: Optional[ClueMemory] = None,
		  rounds: int = 3, time_limit: float = 4.0) -> Result:
	"""rows: the grid (right to left, '#' black). clues: {"across": {n: clue}, "down": {n: clue}}."""
	slots = grid_slots(rows)
	clue_of = {slot_id(s): clues.get(s.direction, {}).get(s.number) for s in slots}
	candidates = [dict() for _ in slots]

	def add(i, answers, top_weight):
		for rank, answer in enumerate(answers):
			if len(answer) == slots[i].length:
				w = top_weight / (1 + rank)
				candidates[i][answer] = max(candidates[i].get(answer, 0.0), w)

	if memory is not None:
		known = memory.lookup((clue_of[slot_id(s)], s.length) for s in slots if clue_of[slot_id(s)])
		for i, s in enumerate(slots):
			if clue_of[slot_id(s)]:
				add(i, known.get((clue_of[slot_id(s)], s.length), []), MEMORY_WEIGHT)

	asked_patterns: dict = {}
	choice: list = [None] * len(slots)
	done = 0
	for done in range(1, rounds + 1):
		letters = {}
		for i, answer in enumerate(choice):
			if answer:
				letters.update(zip(slots[i].cells, answer))
		requests = []
		for i, s in enumerate(slots):
			sid = slot_id(s)
			if choice[i] or not clue_of[sid]:
				continue
			p = pattern(s, letters)
			if asked_patterns.get(sid) == p:
				continue  # asked exactly this before: a new answer is unlikely
			if done == 1 and candidates[i]:
				continue  # the memory knows this clue: ask Gemini only if it doesn't fit
			asked_patterns[sid] = p
			requests.append({"id": sid, "clue": clue_of[sid], "length": s.length, "pattern": p})
		if requests:
			answers = suggest(requests)
			for i, s in enumerate(slots):
				add(i, answers.get(slot_id(s), []), 1.0)
		elif done > 1:
			break
		choice = best_fill(slots, candidates, time_limit)
		if all(choice[i] or not clue_of[slot_id(s)] for i, s in enumerate(slots)):
			break

	grid = [list(row) for row in rows]
	for r, row in enumerate(grid):
		for c, ch in enumerate(row):
			if ch != "#":
				grid[r][c] = "."
	for i, answer in enumerate(choice):
		if answer:
			for (r, c), ch in zip(slots[i].cells, answer):
				grid[r][c] = ch
	words = {slot_id(s): choice[i] for i, s in enumerate(slots) if choice[i]}
	unsolved = [slot_id(s) for i, s in enumerate(slots) if not choice[i]]
	return Result(["".join(row) for row in grid], words, unsolved, clue_of, done)
