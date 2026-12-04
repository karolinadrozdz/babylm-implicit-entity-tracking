"""
Story generator for the implicit entity tracking task.

A character puts objects into containers and moves some of them. Each story ends with
"Later, <name> picked up the <object> from the". The model does not generate text: we compare the
probability it assigns to each of the five locations (box, drawer, bag, basket, cabinet; chance 20%) as
the next word, and the item is correct if the object's current location is the most probable.
Every location in a story is mentioned once.

    Level  Objects  Locations mentioned  Location changes  Items
    C1     1        1                    0                 50
    C2     1        2                    1                 50
    C3     2        3                    2                 100
    C4     3        4                    2                 150
    C5     4        5                    3                 200

The default seed (2026) gives the 550 items evaluated in our report.

Usage:
    python stories.py --show 1      # print example stories
    python stories.py --out data    # write data/implicit_entity_tracking.jsonl
    from stories import generate; items = generate()
"""
import argparse
import json
import random
import re
from pathlib import Path

# Vocabulary
LOCATIONS = ["box", "drawer", "bag", "basket", "cabinet"]
CHARACTERS = ["Lila", "Emma", "Anna", "Sophia", "Mia", "Dora"]
OBJECTS = ["ring", "key", "postcard", "pen", "bookmark", "book", "wallet", "watch", "coin", "photo", "scarf", "letter"]
DISTRACTORS = ["She glanced out the window.", "She paused to check her phone.", "She took a sip of water.",
               "She paused for a moment to stretch."]

# Design
OBJECTS_PER_LEVEL = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4}
SEED, N_PER_CELL = 2026, 50
TASK = "implicit_entity_tracking"


def unused_adjective_draw():
    """Adjective draw from the paper's templates; unused, kept so the seed gives the evaluated items."""
    if random.random() < 0.3:
        random.choice(["red", "blue", "small", "big", "colorful", "modern", "vintage"])


def story(level):
    """One story: text, character, actions, objects, locations."""
    character = random.choice(CHARACTERS)
    s = [f"{character} began tidying up her room."]
    n_obj = OBJECTS_PER_LEVEL[level]
    o = [random.choice(OBJECTS)] if n_obj == 1 else random.sample(OBJECTS, n_obj)
    l = [random.choice(LOCATIONS)] if level == 1 else random.sample(LOCATIONS, level)
    for _ in l:
        unused_adjective_draw()
    act = lambda kind, obj, frm, to: dict(action=kind, object=obj, **{"from": frm, "to": to})

    if level == 1:  # C1
        s.append(f"She picked up a {o[0]} and put it into the {l[0]}.")
        actions = [act("put", o[0], None, l[0])]
    elif level == 2:  # C2
        s += [f"She picked up a {o[0]} and placed it into the {l[0]}.", f"She moved the {o[0]} to the {l[1]}."]
        actions = [act("put", o[0], None, l[0]), act("move", o[0], l[0], l[1])]
    elif level == 3:  # C3
        s += [f"She picked up a {o[0]} and carefully placed it into the {l[0]}, where she noticed a {o[1]}.",
              f"Curious, she moved the {o[0]} to the {l[1]}.", f"Then, she moved the {o[1]} to the {l[2]}."]
        actions = [act("put", o[0], None, l[0]), act("notice", o[1], l[0], None), act("move", o[0], l[0], l[1]),
                   act("move", o[1], l[0], l[2])]
    else:  # C4 and C5
        s += [f"She picked up a {o[0]} and carefully placed it into the {l[0]}.",
              f"While organizing, she noticed a {o[1]} in the {l[1]}.",
              f"Curious, she moved the {o[1]} to the {l[2]} and found a {o[2]} there.",
              f"She put the {o[2]} into the {l[3]}." if level == 4 else
              f"She picked up the {o[2]} and put it into the {l[3]}."]
        actions = [act("put", o[0], None, l[0]), act("notice", o[1], l[1], None), act("move", o[1], l[1], l[2]),
                   act("put", o[2], None, l[3])]
        if level == 5:  # C5: fourth object
            s.append(f"Then, {character} moved the {o[3]} to the {l[4]}.")
            actions.append(act("move", o[3], None, l[4]))
    s.append(random.choice(DISTRACTORS))  # distractor sentence
    return " ".join(s), character, actions, o, l


def final_location(actions, obj):
    """Where the object is at the end of the story."""
    last = [x for x in actions if x["object"] == obj][-1]
    return last["to"] if last["to"] is not None else last["from"]


def earlier_locations(actions, obj, text):
    """Where the object was before its final location."""
    acts = [x for x in actions if x["object"] == obj]
    locs = {x[k] for x in acts for k in ("from", "to")} - {None}
    if re.search(rf"found a {re.escape(obj)} there", text):  # found where the previous move ended
        moves = [x for x in actions[:actions.index(acts[0])] if x["action"] == "move"]
        locs.add(moves[-1]["to"])
    return locs - {final_location(actions, obj)}


def option_roles(actions, objects, mentioned, text, target):
    """Correct location, and the role of each wrong location in the story (for analysis, not scoring)."""
    correct, roles = final_location(actions, target), {}
    for loc in LOCATIONS:
        if loc == correct:
            continue
        r = []
        if loc in earlier_locations(actions, target, text):
            r.append("target_previous")
        if any(final_location(actions, o) == loc for o in objects if o != target):
            r.append("other_object_final")
        if any(loc in earlier_locations(actions, o, text) for o in objects if o != target):
            r.append("other_object_previous")
        if loc not in mentioned:
            r.append("unmentioned")
        roles[loc] = r
    return correct, roles


def generate(seed=SEED, n=N_PER_CELL, max_tries=1000):
    """All items, in a fixed order, with unique prompts."""
    random.seed(seed)
    seen, items = set(), []
    for level, n_obj in OBJECTS_PER_LEVEL.items():
        for focus in range(n_obj):
            for i in range(n):
                for _ in range(max_tries):  # redraw until the prompt is new
                    text, character, actions, objs, mentioned = story(level)
                    target = objs[focus]
                    correct, roles = option_roles(actions, objs, set(mentioned), text, target)
                    # wrong-location draw from the paper's two-option format; unused, kept for the seed
                    random.choice([loc for loc in mentioned if loc != correct] or
                                  [loc for loc in LOCATIONS if loc != correct])
                    prefix = f"{text} Later, {character} picked up the {target} from the"
                    if prefix not in seen:
                        break
                else:
                    raise RuntimeError(f"no new unique story for C{level}, object {focus}")
                seen.add(prefix)
                items.append({
                    "id": f"c{level}_f{focus}_{i:03d}", "complexity": level, "focus": focus, "UID": f"c{level}_f{focus}",
                    "object": target, "n_objects": len(objs), "n_locations_mentioned": len(mentioned),
                    "input_prefix": prefix,
                    "options": [f" {correct}"] + [f" {loc}" for loc in LOCATIONS if loc != correct],
                    "label": 0, "correct_location": correct, "option_roles": roles,
                })
    check(items)
    return items


def check(items):
    """Design checks."""
    assert len({it["input_prefix"] for it in items}) == len(items), "duplicate prompts"
    for it in items:
        story_text = it["input_prefix"].rsplit(" Later,", 1)[0]
        mentions = re.findall(rf"\b({'|'.join(LOCATIONS)})\b", story_text)
        assert len(mentions) == len(set(mentions)) == it["complexity"] == it["n_locations_mentioned"], it["id"]
        assert "from the" not in story_text, it["id"]
        assert [o.strip() for o in it["options"]][0] == it["correct_location"], it["id"]
        assert sorted(o.strip() for o in it["options"]) == sorted(LOCATIONS), it["id"]


def to_jsonl(items):
    return "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n", type=int, default=N_PER_CELL, help="items per (level, asked-about object) cell")
    p.add_argument("--out", type=Path, help=f"write <out>/{TASK}.jsonl")
    p.add_argument("--show", type=int, default=0, help="print this many examples per cell")
    args = p.parse_args()
    items = generate(args.seed, args.n)
    print(f"{len(items)} items, checks passed")
    if args.show:
        shown = {}
        for it in items:
            if shown.setdefault(it["UID"], 0) < args.show:
                shown[it["UID"]] += 1
                print(f"  [{it['id']}] {it['input_prefix']} ->{it['options'][0]}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{TASK}.jsonl").write_text(to_jsonl(items), encoding="utf-8")
        print(f"  -> {args.out / f'{TASK}.jsonl'}")


if __name__ == "__main__":
    main()
