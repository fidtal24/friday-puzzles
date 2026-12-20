# Friday Puzzles (חידות שישי) solver

Solves the puzzles of the Friday newspaper and writes each solution on the newspaper photo in
handwriting. Upload one photo or several at once: every photo is checked for every kind of puzzle
the app knows, and each puzzle found is solved its own way.

Supported so far:
- **Letters and numbers (אותיות ומספרים):** addition/subtraction, multiplication and long division,
  regular and "x" variants.
- **Sudoku:** the page of 4 sudokus (easy, medium, hard and diagonal), returned as one solved page.

![example](image/example_solved.jpg)

## Web app

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn web.app:app --reload
# open http://localhost:8000
```

1. Upload the photo as it is. The puzzle, its symbols and the words are found automatically
   (`web/extract.py`), and the digits are written above-left of every symbol, like by hand.
2. The words it read are shown for checking. Fix them and solve again if needed.
3. If the automatic reading fails: type the letters (one number per row, same order as
   `nums/nums.txt`) and drag a rectangle around the puzzle's letters.

### Adding examples

Put the photo under `examples/` and its words (in the `nums.txt` order) in
`examples/answers.json`, then run `.venv/bin/python tools/build_letter_templates.py`. The newspaper's
own letters are learned from these, so the letters shown on the page get more accurate with every
example. `tests/test_web.py` checks every example.

Reading the letters needs no OCR. The solver only needs to know which symbols are the same
letter, so symbols are grouped by how they look (9 groups for letter puzzles, `x`/`-` for x
puzzles). A grouping is accepted only if it gives exactly one solution.

Without a photo, the puzzle is drawn on paper and solved in handwriting.

### Deploying

The `Dockerfile` runs the app on `$PORT` (default 8000), so it works on any container host
(Render, Fly.io, Railway, Google Cloud Run, Hugging Face Spaces).

## Sudoku

A photo of the newspaper's sudoku page (4 grids: easy, medium, hard and diagonal) is recognised
automatically: the same upload returns the page with every empty cell filled in handwriting.

- `web/sudoku_extract.py` finds each grid by its thick blue box lines (every 3x3 box is measured
  on its own, so a bent page still lines up), reads the printed digits against templates learned
  from the examples (`web/digit_templates.npz`), and checks the reading with the solver.
- `nums/sudoku.py` solves classic and diagonal sudokus. The diagonal one doesn't need to be named:
  it is the grid that has a single solution only with the diagonal rule.
- To add an example: put the photo in `examples/sudoku/weekN/`, add its printed digits to
  `examples/sudoku/answers.json`, then run `.venv/bin/python tools/build_digit_templates.py`.

## Crossword (תשבץ)

The weekly Hebrew crossword: the grid is read from the photo (each cell found on its own, so a
bent page works), the clues are read by Gemini, and the answers come from the clue memory and
Gemini, fitted together where words cross. Letters are written in Hebrew cursive (Ktav Yad CLM,
GPL, `web/fonts/`), in regular forms only (no final letters). It takes a few minutes per puzzle.

- **Gemini key:** `GEMINI_API_KEY` in the gitignored `.env` (local) or the Cloud Run service's
  environment. Free tier: 20 requests a model a day; `crossword/gemini.py` falls back through
  several models. A crossword needs about 3–4 requests.
- **Clue memory:** (clue, number of cells) → every answer seen. Firestore on Cloud Run,
  `crossword/clue_memory.local.json` locally. Only fully solved grids are learned from.
- **Code:** `crossword/` (`extract.py` grid, `grid.py` numbering, `solve.py` fitting,
  `gemini.py`, `clue_memory.py`, `pipeline.py`).
- **Examples:** `examples/regularCrossword/` (week1, week2 with its answer key in
  `answers.json`, and `archive/<friday>/{unsolved,solved}.jpg`).

## Command line

```bash
cd nums && python3 nums_solver.py   # solves nums/nums.txt and appends to samples/archived_solutions.txt
```

## Tests

```bash
.venv/bin/pip install pytest httpx && .venv/bin/python -m pytest
```

`tests/test_solver.py` checks every puzzle in `samples/archived_solutions.txt`.

## How the solver works

The search assigns digits to letters as it goes and checks each number one column at a time.
Addition and multiplication are built from the units digit, and the lowest k digits of every
derived row are checked as soon as they are known. Long division enumerates divisor × quotient
digits against the subtraction rows. All 85 archived puzzles solve in about 3 seconds in total;
the old brute force took up to ~30 seconds for a single puzzle.

Fonts: Caveat, Amatic SC and Noto Sans Hebrew, all under the SIL Open Font License (`web/fonts/`).
