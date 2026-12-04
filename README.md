# Implicit entity tracking for BabyLM

A BabyLM version of the implicit entity tracking task from [Drożdż and Heilbron (2026)](https://aclanthology.org/2026.emnlp-main.2231/).

Each item is a short story in which a character places objects in different locations and then moves them around.
The last sentence refers back to one of the objects and stops just before naming its location ("Later, Emma picked
up the letter from the"). Each of the five possible locations is scored as a continuation of this sentence, and the
item is correct if the model assigns the highest probability to the object's current location. 

> Emma began tidying up her room. She picked up a letter and carefully placed it into the box, where she noticed a
> pen. Curious, she moved the letter to the cabinet. Then, she moved the pen to the drawer. She paused to check her
> phone. Later, Emma picked up the letter from the → **cabinet** / box / drawer / bag / basket

The stories are generated from templates by `stories.py`, so no data files are stored. The default seed (2026)
gives the 550 items we evaluated in the report.

## Design

| Level | Objects | Locations mentioned | Location changes | Items |
|---|---|---|---|---|
| C1 | 1 | 1 | 0 | 50 |
| C2 | 1 | 2 | 1 | 50 |
| C3 | 2 | 3 | 2 | 100 |
| C4 | 3 | 4 | 2 | 150 |
| C5 | 4 | 5 | 3 | 200 |

Every item has the same five options (box, drawer, bag, basket, cabinet), so chance is 20%. Each location in a
story is mentioned once, so the answer cannot be found by counting mentions. 

## Usage

```bash
pip install -r requirements.txt

python stories.py --show 1                           # print example stories
python stories.py --out data                         # write data/implicit_entity_tracking.jsonl
python evaluate.py --models BabyLM-community/babylm-baseline-10m-gpt2
python evaluate.py --models <model> --out results     # also save per-item results
python evaluate.py --models <model> --limit 2         # quick test on a few items
python tests/test_stories.py                         # check that the generator reproduces our items
```

`evaluate.py` prints the accuracy at each level and a single score per model. Other options: `--revision`,
`--seed`, `--batch-size`, `--device`.

## Scoring

We use the causal zero-shot scoring of the BabyLM evaluation pipeline. Each option is scored by the summed
log-probability of its tokens after `input_prefix`. An item is correct if the correct option scores highest; a tie
between k options counts as 1/k.

The score of a model is the mean accuracy over the five levels, so each level counts equally. This mirrors how the
pipeline averages Kim and Schuster's entity-tracking task over its `numops` subsets.

Models are loaded with `AutoModelForCausalLM` and `trust_remote_code=True`. GPT-BERT models are scored as causal
(left-to-right) models; their code requires `transformers` < 5.

## Data format

Each line of `data/implicit_entity_tracking.jsonl` uses the BabyLM entity-tracking format (`input_prefix`, `options`
with the correct option first, `label` 0), with these additional fields:

| Field | Meaning |
|---|---|
| `id`, `UID` | item id (e.g. `c3_f0_000`) and its level and focus object (`c3_f0`) |
| `complexity` | level, 1–5 |
| `focus`, `object` | the object the item asks about |
| `n_objects`, `n_locations_mentioned` | story size |
| `correct_location` | the answer |
| `option_roles` | the role of each wrong location in the story, for error analysis |

To run the file in the BabyLM pipeline, the entity tracking reader should take the subset from `complexity`
instead of `numops`, e.g. `f"{file_name.stem}_c{raw_dict['complexity']}"`.

## Files

| File | |
|---|---|
| `stories.py` | story templates and item generator |
| `evaluate.py` | scoring |
| `tests/test_stories.py` | reproducibility and design checks |
| `requirements.txt` | dependencies |

## Citation

Karolina Drożdż and Micha Heilbron. 2026. Entity tracking emerges in sub-billion parameter language models and
exceeds human performance in naturalistic narratives. In *Proceedings of the 2026 Conference on Empirical Methods in
Natural Language Processing*, pages 50787–50800, Budapest, Hungary. Association for Computational Linguistics.

```bibtex
@inproceedings{drozdz-heilbron-2026-entity,
    title = "Entity tracking emerges in sub-billion parameter language models and exceeds human performance in naturalistic narratives",
    author = "Dro{\.z}d{\.z}, Karolina and Heilbron, Micha",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.2231/",
    pages = "50787--50800",
}
```

## License

MIT
