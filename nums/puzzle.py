"""Puzzle types and a pruning solver for the "letters and numbers" puzzle.

Every puzzle is an arithmetic exercise whose digits were replaced by letters (the same letter is
always the same digit and different letters are different digits) or, in the "x" variant, by
'x' (one specific digit) and '-' (any other digit). Exactly one digit of 0-9 does not appear.

Solving strategy
----------------
A few of the numbers in each exercise are "free": once they are known, the rest of the exercise
can be computed. The solver assigns the free numbers one after another, and every number it
tries must agree with the letter->digit mapping built so far (a letter that is already known
fixes its digit, a new letter may only take an unused digit). After each free number, the puzzle
may compute some of the derived numbers and check them too, so wrong branches are dropped
early instead of trying every pair of numbers in the full numeric range.
"""
from __future__ import annotations

import time
from typing import Iterator, Optional

X = "x"
DASH = "-"


# --------------------------------------------------------------------------------------------
# Mapping state
# --------------------------------------------------------------------------------------------
class LetterState:
	"""Bijective letter <-> digit mapping, used for regular (letter) puzzles."""

	__slots__ = ("l2d", "d2l")

	def __init__(self, l2d: Optional[dict] = None, d2l: Optional[dict] = None):
		self.l2d = l2d if l2d is not None else {}
		self.d2l = d2l if d2l is not None else {}

	def copy(self) -> "LetterState":
		return LetterState(dict(self.l2d), dict(self.d2l))

	def candidates(self, word: str) -> Iterator[tuple[str, "LetterState"]]:
		"""All numbers (as strings) that can be written as `word` under this mapping."""
		yield from self._fill(word, 0, [], self)

	def _fill(self, word, pos, digits, state):
		if pos == len(word):
			yield "".join(digits), state
			return

		letter = word[pos]
		known = state.l2d.get(letter)

		if known is not None:
			if pos == 0 and known == "0" and len(word) > 1:
				return
			digits.append(known)
			yield from self._fill(word, pos + 1, digits, state)
			digits.pop()
			return

		for d in "0123456789":
			if d in state.d2l or (pos == 0 and d == "0" and len(word) > 1):
				continue
			new_state = state.copy()
			new_state.l2d[letter] = d
			new_state.d2l[d] = letter
			digits.append(d)
			yield from self._fill(word, pos + 1, digits, new_state)
			digits.pop()

	def accepts(self, num: str, word: str) -> Optional["LetterState"]:
		"""Returns the extended mapping if `num` can be written as `word`, else None."""
		if len(num) != len(word):
			return None

		l2d, d2l = self.l2d, self.d2l
		new_state = None

		for letter, d in zip(word, num):
			known = l2d.get(letter)
			if known is not None:
				if known != d:
					return None
				continue
			if d in d2l:
				return None
			if new_state is None:
				new_state = self.copy()
				l2d, d2l = new_state.l2d, new_state.d2l
			l2d[letter] = d
			d2l[d] = letter

		return new_state or self

	def is_complete(self) -> bool:
		return True

	def used_digits(self) -> set[str]:
		return set(self.d2l)


class GroupState:
	"""For letters read from a photo: every 'letter' is a group of symbols that surely are the
	same letter, but two groups that look alike may still be one letter. Such groups may share
	a digit; all other groups must differ. Exactly 9 digits are used, as in every puzzle."""

	__slots__ = ("compat", "l2d", "d2l", "deadline")

	def __init__(self, compat: dict, l2d: Optional[dict] = None, d2l: Optional[dict] = None,
				 deadline: Optional[float] = None):
		self.compat = compat  # group -> set of groups it may share a digit with
		self.l2d = l2d if l2d is not None else {}
		self.d2l = d2l if d2l is not None else {}  # digit -> tuple of groups
		self.deadline = deadline  # time.monotonic() after which the search gives up

	def copy(self) -> "GroupState":
		if self.deadline is not None and time.monotonic() > self.deadline:
			raise TimeoutError("grouping search took too long")
		return GroupState(self.compat, dict(self.l2d), dict(self.d2l), self.deadline)

	def _can_take(self, letter, d) -> bool:
		others = self.d2l.get(d)
		if not others:
			return True
		ok = self.compat.get(letter, ())
		return all(o in ok for o in others)

	def _take(self, letter, d):
		self.l2d[letter] = d
		self.d2l[d] = self.d2l.get(d, ()) + (letter,)

	def candidates(self, word: str) -> Iterator[tuple[str, "GroupState"]]:
		yield from self._fill(word, 0, [], self)

	def _fill(self, word, pos, digits, state):
		if pos == len(word):
			yield "".join(digits), state
			return
		letter = word[pos]
		known = state.l2d.get(letter)
		if known is not None:
			if pos == 0 and known == "0" and len(word) > 1:
				return
			digits.append(known)
			yield from self._fill(word, pos + 1, digits, state)
			digits.pop()
			return
		for d in "0123456789":
			if (pos == 0 and d == "0" and len(word) > 1) or not state._can_take(letter, d):
				continue
			new_state = state.copy()
			new_state._take(letter, d)
			digits.append(d)
			yield from self._fill(word, pos + 1, digits, new_state)
			digits.pop()

	def accepts(self, num: str, word: str) -> Optional["GroupState"]:
		if len(num) != len(word):
			return None
		state = self
		copied = False
		for letter, d in zip(word, num):
			known = state.l2d.get(letter)
			if known is not None:
				if known != d:
					return None
				continue
			if not state._can_take(letter, d):
				return None
			if not copied:
				state = state.copy()
				copied = True
			state._take(letter, d)
		return state

	def is_complete(self) -> bool:
		return len(self.d2l) == 9

	def used_digits(self) -> set[str]:
		return set(self.d2l)


class XState:
	"""'x' is one fixed digit, '-' is any other digit. All in all 9 different digits are used."""

	__slots__ = ("x", "used")

	def __init__(self, x: str, used: Optional[frozenset] = None):
		self.x = x
		self.used = used if used is not None else frozenset()

	def candidates(self, word: str) -> Iterator[tuple[str, "XState"]]:
		options = []
		for pos, symbol in enumerate(word):
			if symbol == X:
				if pos == 0 and self.x == "0" and len(word) > 1:
					return
				options.append((self.x,))
			else:
				options.append(tuple(d for d in "0123456789"
									 if d != self.x and not (pos == 0 and d == "0" and len(word) > 1)))

		for digits in _product(options):
			num = "".join(digits)
			yield num, XState(self.x, self.used | set(num))

	def accepts(self, num: str, word: str) -> Optional["XState"]:
		if len(num) != len(word):
			return None

		x = self.x
		for symbol, d in zip(word, num):
			if (symbol == X) != (d == x):
				return None

		return XState(x, self.used | set(num))

	def is_complete(self) -> bool:
		return len(self.used) == 9 and self.x in self.used

	def used_digits(self) -> set[str]:
		return set(self.used)


def _product(options):
	# itertools.product, written out to keep the generator lazy and import-free.
	if not options:
		yield ()
		return
	for head in options[0]:
		for tail in _product(options[1:]):
			yield (head,) + tail


# --------------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------------
class Solver():
	def solve(self, puzzle: "Puzzle"):
		solutions = self.find_all(puzzle)
		puzzle.all_solutions = solutions

		if solutions:
			# Several solutions are very rare; keep the smallest one for a stable result.
			nums = min(solutions, key=lambda nums: [int(n) for n in nums])
			puzzle.solution = nums
			puzzle.missing_num = 45 - sum(int(d) for d in set("".join(nums)))

	def find_all(self, puzzle: "Puzzle") -> list[list[str]]:
		solutions = []
		if puzzle.is_x:
			initial_states = [XState(d) for d in "0123456789"]
		elif puzzle.group_compat is not None:
			initial_states = [GroupState(puzzle.group_compat,
										 deadline=getattr(puzzle, "group_deadline", None))]
		else:
			initial_states = [LetterState()]

		for initial in initial_states:
			for values, state in puzzle.generate(initial):
				nums = puzzle.build(values)
				if nums is None or len(nums) != len(puzzle.words):
					continue
				for num, word in zip(nums, puzzle.words):
					state = state.accepts(num, word)
					if state is None:
						break
				if state is not None and state.is_complete() and nums not in solutions:
					solutions.append(nums)

		return solutions


def digit_at(num: int, k: int) -> str:
	"""k-th digit of num, counting from the right (0 = units)."""
	return str(num // 10 ** k % 10)


def check_column(state, num: int, k: int, word: str):
	"""Checks only the k-th digit (from the right) of num against word."""
	if state is None or k >= len(word):
		return state
	return state.accepts(digit_at(num, k), word[-1 - k])


def first_digit_range(word: str, pos: int) -> range:
	# A number never starts with 0, unless it is a single digit.
	return range(1 if pos == 0 and len(word) > 1 else 0, 10)


# --------------------------------------------------------------------------------------------
# Printer (terminal output)
# --------------------------------------------------------------------------------------------
class Printer():
	def print(self, puzzle: "Puzzle"):
		# print method behave a bit different if called before the solve or after.
		# If before, it prints puzzle's name and prints the words. If after prints the solution.
		is_before = (len(puzzle.solution) == 0)
		if is_before:
			print(puzzle.name + "\n")
		lines_to_print = (list(puzzle.words if is_before else puzzle.solution)).copy()
		lines_to_print = puzzle.add_spaces(lines_to_print)
		lines_to_print = puzzle.add_underscore(lines_to_print)
		self.add_missing_number(lines_to_print, puzzle, is_before)
		self.print_lines(lines_to_print)

	def add_missing_number(self, lines: list[str], puzzle: "Puzzle", is_before: bool):
		if is_before:
			lines.append("")
		elif puzzle.solution:
			lines.append("\nmissing number is:" + str(puzzle.missing_num))
		else:
			lines.append("\nno solution found")

	def print_lines(self, lines: list[str]):
		for line in lines:
			print(line)

	# Helper methods to help virtual methods.
	def under_score(self, text: str) -> str:
		return "\033[4m" + text + "\033[0m"

	def spaces(self, num_of_spaces: int) -> str:
		return " " * num_of_spaces


# --------------------------------------------------------------------------------------------
# Puzzles
# --------------------------------------------------------------------------------------------
class Puzzle():
	def __init__(self, words: list[str]):
		words = [word.strip() for word in words]
		self.is_x = words[0][0] in [X, DASH]
		# Hebrew is stored right-to-left, numbers are read left-to-right.
		self.words = words if self.is_x else list(word[::-1] for word in words)
		self.solver = Solver()
		self.printer = Printer()
		self.lens = list((len(word) for word in words))
		self.solution = []
		self.all_solutions = []
		self.missing_num = None
		self.name = self.__class__.__name__ + ("_x" if self.is_x else "")
		# For letters read from a photo: which symbol groups may be the same letter.
		self.group_compat: Optional[dict] = None

	def print(self):
		self.printer.print(self)

	def solve(self):
		self.solver.solve(self)

	# --- hooks for the solver -----------------------------------------------------------------
	def generate(self, state) -> Iterator[tuple[list[int], object]]:
		"""Yields the free numbers of the exercise (and the mapping they lead to)."""
		raise NotImplementedError

	def build(self, values: list[int]) -> Optional[list[str]]:
		"""All the numbers of the exercise, in the order of self.words."""
		raise NotImplementedError

	def fill_from_right(self, word: str, state, check) -> Iterator[tuple[int, object]]:
		"""Builds a number for `word` one digit at a time, starting from the units digit.

		After each digit, check(k, value_so_far, state) may verify every other number whose
		k-th digit is already determined, and returns the new state (or None to prune)."""
		n = len(word)

		def fill(k, state, value, power):
			if k == n:
				yield value, state
				return
			pos = n - 1 - k
			for d in first_digit_range(word, pos):
				s = state.accepts(str(d), word[pos])
				if s is None:
					continue
				v = value + d * power
				s = check(k, v, s)
				if s is not None:
					yield from fill(k + 1, s, v, power * 10)

		yield from fill(0, state, 0, 1)

	# --- layout -------------------------------------------------------------------------------
	def add_spaces(self, lines: list[str]) -> list[str]:
		raise NotImplementedError

	def add_underscore(self, lines: list[str]) -> list[str]:
		raise NotImplementedError

	def underlined_rows(self) -> list[int]:
		"""Rows (of add_spaces' output) that have a line drawn under them."""
		return []


class PlusMinus(Puzzle):
	# words: [sum, num1, num2, diff] where num1 = num2 + diff and sum = num1 + num2.

	def generate(self, state):
		# num2 and diff are built together, column by column from the right: the lowest k
		# digits of num1 and sum only depend on the lowest k digits of num2 and diff.
		w_sum, w_num1, w_num2, w_diff = self.words
		columns = max(len(w_num2), len(w_diff))

		def options(word, k):
			if k >= len(word):
				return (0,)
			return first_digit_range(word, len(word) - 1 - k)

		def fill(k, state, i, j, power):
			if k == columns:
				yield [i, j], state
				return
			for a in options(w_num2, k):
				s1 = state if k >= len(w_num2) else state.accepts(str(a), w_num2[-1 - k])
				if s1 is None:
					continue
				ni = i + a * power
				for b in options(w_diff, k):
					s = s1 if k >= len(w_diff) else s1.accepts(str(b), w_diff[-1 - k])
					if s is None:
						continue
					nj = j + b * power
					s = check_column(s, ni + nj, k, w_num1)
					s = check_column(s, 2 * ni + nj, k, w_sum)
					if s is not None:
						yield from fill(k + 1, s, ni, nj, power * 10)

		yield from fill(0, state, 0, 0, 1)

	def build(self, values):
		return self.init_nums(*values)

	def init_nums(self, i: int, j: int) -> list[str]:
		return [str(i + j + i), str(i + j), str(i), str(j)]

	def add_spaces(self, lines: list[str]) -> list[str]:
		for i in range(1, 4):
			lines[i] = self.printer.spaces(self.lens[0] - self.lens[i]) + lines[i]
		return lines

	def add_underscore(self, lines: list[str]) -> list[str]:
		lines[0] = self.printer.under_score(lines[0])
		lines[2] = self.printer.under_score(lines[2])

		return lines

	def underlined_rows(self):
		return [0, 2]


class Multiplication(Puzzle):
	# words[i, j, [a, b, c, ...], p] -> [a, b, c, ...]: are the partial productions.

	def generate(self, state):
		# The multiplier is short: try every multiplier that fits, then build the multiplicand
		# from the right. Its lowest k digits already fix the lowest k digits of every partial
		# product and of the final product.
		w_i, w_j, w_p = self.words[0], self.words[1], self.words[-1]
		partial_words = self.words[2:-1]

		for j_str, s in state.candidates(w_j):
			j = int(j_str)
			multipliers = [int(d) for d in reversed(j_str)]

			def check(k, i, s, j=j, multipliers=multipliers):
				for d, word in zip(multipliers, partial_words):
					s = check_column(s, i * d, k, word)
				return check_column(s, i * j, k, w_p)

			for i, final in self.fill_from_right(w_i, s, check):
				yield [i, j], final

	def build(self, values):
		i, j = values
		nums = self.init_nums(i, j)
		return nums

	def init_nums(self, i: int, j: int) -> list[str]:
		nums = [str(i), str(j)]
		j_to_str = str(j)

		for k in range(self.lens[1]):
			nums.append(str(i * int(j_to_str[- 1 - k])))

		nums.append(str(i * j))

		return nums

	def add_spaces(self, lines: list[str]) -> list[str]:
		longest = self.lens[-1]

		for i in range(2):
			lines[i] = self.printer.spaces(longest - self.lens[i]) + lines[i]

		for i in range(2, len(lines) - 1):
			lines[i] = self.printer.spaces(longest - self.lens[i] - i + 2) + lines[i]

		return lines

	def add_underscore(self, lines: list[str]) -> list[str]:
		longest = self.lens[-1]
		start_num1 = longest - self.lens[0]
		start_num_2 = longest - self.lens[-2]
		lines[1] = lines[1][:start_num1] + self.printer.under_score(lines[1][start_num1:])
		lines[-2] = self.printer.under_score(lines[-2] + self.printer.spaces(start_num_2))

		return lines

	def underlined_rows(self):
		return [1, len(self.words) - 2]


class Division(Puzzle):
	# words: [dividend, divisor, quotient, remainder, sub1, part2, sub2, part3, sub3, ...]

	def generate(self, state):
		# divisor * (each non zero quotient digit) is a subtracted number, which prunes almost
		# every (divisor, quotient) pair. The remainder is then built from the right, checking
		# the dividend = divisor * quotient + remainder column by column.
		w_i, w_j, w_q, w_r = self.words[:4]
		steps = (len(self.words) - 3) // 2

		for j_str, s_j in state.candidates(w_j):
			j = int(j_str)
			if j == 0:
				continue
			for q, s in self._quotients(j, s_j, w_q, steps):
				jq = j * q

				def check(k, r, s, jq=jq):
					return check_column(s, jq + r, k, w_i)

				for r, final in self.fill_from_right(w_r, s, check):
					if r < j:
						yield [j, q, r], final

	def _quotients(self, j, state, word, steps):
		# Quotient digits from the left: every non zero digit d adds the subtracted row j * d.
		n = len(word)

		def fill(pos, state, value, step):
			if pos == n:
				if step == steps:
					yield value, state
				return
			for d in first_digit_range(word, pos):
				s = state.accepts(str(d), word[pos])
				if s is None:
					continue
				if d:
					if step == steps:
						continue
					s = s.accepts(str(j * d), self.words[4 + 2 * step])
					if s is None:
						continue
				yield from fill(pos + 1, s, value * 10 + d, step + (1 if d else 0))

		yield from fill(0, state, 0, 0)

	def build(self, values):
		j, q, r = values
		return self.init_nums(j * q + r, j)

	# [i, j, q, m, sub1, part2, sub2, part3, sub3, ...]
	def init_nums(self, i: int, j: int) -> list[str]:
		"""Long division, written the way it appears in the puzzle."""
		q, m = divmod(i, j)
		nums = [str(i), str(j), str(q), str(m)]
		current = 0
		first = True

		for digit in str(i):
			current = current * 10 + int(digit)
			if current < j:
				continue  # bring down the next digit (a 0 in the quotient)
			if not first:
				nums.append(str(current))
			first = False
			substractor = j * (current // j)
			nums.append(str(substractor))
			current -= substractor

		return nums

	def add_spaces(self, lines: list[str]) -> list[str]:
		new_lines = []
		line0_spaces = max(self.lens[2] - self.lens[1], 0)
		new_lines.append(lines[0] + "|" + self.printer.spaces(line0_spaces) + lines[1])
		line1_spaces = len(new_lines[0]) - self.lens[4] - self.lens[2]
		new_lines.append(lines[4] + self.printer.spaces(line1_spaces) + lines[2])
		intermediate = int((len(self.lens) - 3) / 2) - 1

		for i in range(intermediate):
			num_of_spaces = self.lens[0] - self.lens[(i * 2) + 5] - (intermediate - i - 1)
			new_lines.append(self.printer.spaces(num_of_spaces) + lines[(i * 2) + 5])
			line_to_space = self.lens[(i * 2) + 5] - self.lens[(i * 2) + 6]
			under_scored = self.printer.spaces(line_to_space) + lines[(i * 2) + 6]
			new_lines.append(self.printer.spaces(num_of_spaces) + under_scored)

		new_lines.append(self.printer.spaces(self.lens[0] - self.lens[3]) + lines[3])

		return new_lines

	def add_underscore(self, lines: list[str]) -> list[str]:
		# lines 0, 1 need a special treatment.
		line0_underscored_part = self.printer.under_score(lines[0][(self.lens[0] + 1):])
		lines[0] = lines[0][:(self.lens[0] + 1)] + line0_underscored_part
		lines[1] = self.printer.under_score(lines[1][:self.lens[4]]) + lines[1][self.lens[4]:]

		# rest of the lines get looped
		intermediate = int((len(self.lens) - 3) / 2) - 1

		for i in range(1, int(len(lines) / 2)):
			num_pos = self.lens[0] - self.lens[(i * 2) + 3] - (intermediate - i - 1)
			spaces = lines[(i * 2) + 1][:num_pos - 1]
			underscored = lines[(i * 2) + 1][num_pos - 1:num_pos + self.lens[(i * 2) + 4]]
			lines[(i * 2) + 1] = spaces + self.printer.under_score(underscored)

		return lines

	def underlined_rows(self):
		rows = len(self.words) - 2
		return [1] + [r for r in range(3, rows - 1, 2)]
