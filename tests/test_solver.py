import ast
import time
from pathlib import Path

import pytest

from nums import puzzle_solver
from tests.puzzle_tests import test_cases

ARCHIVE = Path(__file__).parent.parent / "samples" / "archived_solutions.txt"
archive = [ast.literal_eval(line) for line in ARCHIVE.read_text().splitlines() if line.strip()]


def solve(words):
	solver = puzzle_solver.PuzzleSolver(words)
	solver.solve()
	return solver


@pytest.mark.parametrize("ref, words, name", test_cases, ids=[c[2] for c in test_cases])
def test_known_puzzles(ref, words, name):
	solver = solve(words)
	assert solver.name == name
	assert [int(n) for n in solver.solution] == ref


@pytest.mark.parametrize("words, ref", archive)
def test_archive(words, ref):
	solver = solve(words)
	assert [int(n) for n in solver.solution] == ref
	assert len(solver.puzzle.all_solutions) == 1


def test_division_brings_down_zero():
	# 1623 - 1152 = 471, then the 0 is brought down: 4710 (the old solver wrote 4711).
	words = ['השואבה', 'בית', 'המא', 'תפפ', 'אתהה', 'שהיפ', 'משבפ', 'האשה', 'בית']
	assert solve(words).solution[5] == "4710"


def test_missing_digit():
	solver = solve(['שטח', 'של', 'ייטי', 'ונוף', 'ידידי'])
	assert solver.solution == ['518', '78', '4144', '3626', '40404']
	assert solver.puzzle.missing_num == 9


def test_fast_enough():
	start = time.time()
	for words, _ in archive:
		solve(words)
	assert time.time() - start < 30
