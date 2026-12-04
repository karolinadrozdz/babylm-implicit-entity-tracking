"""Checks for the story generator. Run: python tests/test_stories.py   (or: pytest tests/)"""
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stories  # noqa: E402

# sha256 of the jsonl that seed 2026 gives: the item set evaluated in our report
EXPECTED = "f35b8d4c396c92929614286b683628be64619875b976cb2223e772d382a2b5e1"
CELLS = {1: 50, 2: 50, 3: 100, 4: 150, 5: 200}


def test_reproduces_evaluated_items():
    assert hashlib.sha256(stories.to_jsonl(stories.generate()).encode()).hexdigest() == EXPECTED


def test_design():
    items = stories.generate()
    assert Counter(it["complexity"] for it in items) == CELLS
    for it in items:
        text = it["input_prefix"].rsplit(" Later,", 1)[0]
        locs = re.findall(r"\b(box|drawer|bag|basket|cabinet)\b", text)
        assert len(locs) == len(set(locs)) == it["complexity"]                          # every location mentioned once
        assert "from the" not in text                                                   # moves don't name the old location
        assert not re.search(r"\b(red|blue|small|big|colorful|modern|vintage)\b", text)  # no adjectives
        assert len(it["options"]) == 5 and it["options"][0] == " " + it["correct_location"] and it["label"] == 0
        assert it["input_prefix"].endswith(f"picked up the {it['object']} from the")


def test_other_seed_differs():
    assert [it["input_prefix"] for it in stories.generate(seed=1)] != [it["input_prefix"] for it in stories.generate()]


if __name__ == "__main__":
    for f in (test_reproduces_evaluated_items, test_design, test_other_seed_differs):
        f()
        print(f"{f.__name__}: ok")
