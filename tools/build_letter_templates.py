"""Builds web/letter_templates.npz: what every Hebrew letter looks like in the newspaper.

Reads examples/answers.json ({photo path under examples/: [words, in nums.txt order]}), finds
the symbols in each photo and averages the images of each letter. The templates are only used
to show readable letters in the web page: the solver does not need them.

    .venv/bin/python tools/build_letter_templates.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from web import extract  # noqa: E402


def main():
	answers = json.loads((ROOT / "examples" / "answers.json").read_text())
	samples: dict[str, list[np.ndarray]] = {}

	for photo, words in answers.items():
		if words[0][0] in "x-":
			continue  # nothing to learn about letters
		image = Image.open(ROOT / "examples" / photo)
		image = extract.prepare(image)
		found = extract.extract(image, keep_gray=True)
		if [len(w) for w in found.words] != [len(w) for w in words]:
			print(f"skipping {photo}: found {found.words}")
			continue
		box_h = float(np.percentile([g.h for g in found.all_glyphs()], 75))
		for word, glyphs in zip(words, found.glyphs):
			for letter, glyph in zip(word[::-1], glyphs):  # glyphs are left to right
				samples.setdefault(letter, []).append(
					extract.glyph_image(found.gray, glyph, box_h))
		print(f"{photo}: ok")

	letters = sorted(samples)
	np.savez_compressed(ROOT / "web" / "letter_templates.npz",
						letters=np.array(letters),
						images=np.stack([np.mean(samples[l], axis=0) for l in letters]),
						counts=np.array([len(samples[l]) for l in letters]))
	print("letters:", "".join(letters), "| samples:", sum(len(v) for v in samples.values()))


if __name__ == "__main__":
	main()
