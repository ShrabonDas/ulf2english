# ulf2english

Python port of the Common Lisp `ulf2english` library. Converts ULF (Unscoped Logical Form) trees — nested Python tuples — to English surface strings.

## Environment

Always use the project virtual environment:

```bash
myenv/bin/python       # interpreter
myenv/bin/pytest       # test runner
```

The global Python does not have the dependencies. Dependencies (`ulf_py`, `ttt-py`, `pattern`, `nltk`) are installed as editable packages inside `myenv/`.

## Running tests

```bash
myenv/bin/python -m pytest tests/ -v
```

First run is slow (~2 min total) because `pattern.en` loads its lexicon lazily. This is expected.

## Key files

| Path | Purpose |
|---|---|
| `ulf2english/core.py` | Main pipeline (~1200 lines) |
| `ulf2english/pattern_en.py` | Wrappers for `pattern.en` morphology |
| `ulf2english/adverbialize.py` | Adjective → adverb via WordNet list |
| `tests/test_ulf2english.py` | 20 pytest tests derived from Lisp test suite |
| `repos/ulf2english/` | Git submodule: Lisp source used as reference during porting |
| `resources/wordnet.adv` | WordNet adverb list (JSON) |

## TTT binding rules

When writing TTT rewrite rules, **do not** use `('!', 'pred?')` as an LHS pattern with `'!'` in the template — the `'!'` receives the literal string `'!'`, not the matched value. Use the predicate name directly:

```python
# Wrong — template receives '!' not the matched node
('/', ('!', 'ulf_quote?'), ('quote2surface!', '!'))

# Correct — 'ulf_quote?' binds to the matched node
('/', 'ulf_quote?', ('quote2surface!', 'ulf_quote?'))
```

## pattern.en participles

- **Past participle** ("written", "eaten"): `conjugate(word, tense='past', aspect='progressive')`
- **Present participle** ("writing", "eating"): `conjugate(word, tense='present', aspect='progressive')`

`aspect='perfective'` always returns `None` — never use it.

## ULF conventions

- Trees are nested Python **tuples** (not lists).
- Leaves are lowercase strings (`'run.v'`, `'pres'`, `'you.pro'`) or numbers.
- Tense symbols: `'pres'`, `'past'`, `'cf'` (counterfactual).
- Counterfactual `be` always surfaces as `'were'` regardless of person/number.
