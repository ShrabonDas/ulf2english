ULF2English
=======

[![Build Status](https://travis-ci.com/genelkim/ulf2english.svg?branch=master)](https://travis-ci.com/genelkim/ulf2english)
[![Coverage Status](https://coveralls.io/repos/github/genelkim/ulf2english/badge.svg?branch=master)](https://coveralls.io/github/genelkim/ulf2english?branch=master)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Maps ULFs (Unscoped Logical Forms) to English surface strings.

This repository contains two implementations:
- **Python** — `ulf2english/` package (current, actively maintained)
- **Common Lisp** — `ulf2english.lisp` and friends (original)

---

## Python

### Installation

Requires Python 3.12+. Two dependencies (`ulf-lib-python`, `ttt-py`) are not on PyPI and must be installed from source first; `pattern` and `nltk` are on PyPI and install automatically.

```bash
# 1. Create and activate a virtual environment
python -m venv myenv
source myenv/bin/activate

# 2. Install the two non-PyPI dependencies (adjust paths to where you cloned them)
pip install -e path/to/ulf-lib-python
pip install -e path/to/ttt-py

# 3. Install this package (pulls in pattern and nltk from PyPI automatically)
pip install -e .
```

### Usage

```python
from ulf2english import ulf2english

# Basic sentence
ulf2english(('the.d', ('plur', 'cat.n')), (('pres', 'have.v'), ('k', ('plur', 'tail.n'))))
# → "Cats have tails."

# Question
ulf2english((('sub', 'how.pq',
               (('pres', 'do.aux-s'), 'you.pro',
                (('say.v', ('"', 2, '"')), ('adv-a', ('in.p', '|Latin|')), '*h'))),
              '?'))
# → "How do you say 2 in Latin?"

# Counterfactual
ulf2english(('I.pro', (('pres', 'wish.v'), ('tht', ('I.pro', (('cf', 'be.v'), 'rich.a'))))))
# → "I wish I was rich."
```

ULF trees are nested Python **tuples**; leaves are lowercase strings (e.g. `'run.v'`, `'pres'`) or numbers.

### Running Tests

```bash
myenv/bin/python -m pytest tests/ -v
```

Note: the first run is slow (~2 min) because `pattern.en` JIT-loads its lexicon. Subsequent runs within the same process are fast due to `lru_cache`.

### Architecture

The `ulf2english()` function runs a multi-stage pipeline over the ULF tree:

| Stage | What it does |
|---|---|
| Macro expansion | Expands `sub` hole variables, relativizer info |
| Morphology | Verb conjugation, pluralisation, participles |
| Surface conversion | Passive, progressive, perfect, quotes, possessives |
| Token assembly | Flattens tree to token list, capitalises, punctuates |

Each stage is implemented as a set of TTT (Tree-to-Tree Transduction) rewrite rules applied bottom-up over the tuple tree.

---

## Common Lisp

### Dependencies
- Quicklisp
- [ASDF version 3 or above](https://common-lisp.net/project/asdf/archives/asdf.lisp)
- [TTT](https://github.com/genelkim/ttt)
- [ulf-lib](https://github.com/genelkim/ulf-lib)
- [gute](https://github.com/genelkim/gute)
- [pattern](https://github.com/clips/pattern) — `pip install pattern`
- cl-strings, lisp-unit, drakma, cl-json (loaded automatically via Quicklisp)
- py4cl (loaded automatically via Quicklisp)

Tested on SBCL only.

### Installation
1. Install Quicklisp: https://www.quicklisp.org/beta/
2. Download [asdf.lisp](https://common-lisp.net/project/asdf/#downloads) and include it in `.sbclrc`. Overwrite `quicklisp/asdf.lisp` to avoid the outdated bundled copy.
3. Place other dependencies in a folder accessible to Quicklisp/ASDF ([how-to](https://stackoverflow.com/a/11265601)).
4. Run `script/install-pattern-en.sh` (Python 2) or `pip install pattern` (Python 3).

### Usage

```
$ sbcl
* (ql:quickload :ulf2english)
* (in-package :ulf2english)
* (ulf2english '(This.pro ((pres be.v) (= (a.d sentence.n)))))
"this be a sentence"
```

### Running Tests

```
* (load "test/blocks-world-qa.lisp")
* (in-package :ulf2english)
* (run-tests)
```

Or run all default tests at once:

```
sbcl --load runtest.lisp
```

### After making changes

- Delete fasl files: `rm *.fasl`
- Reload changed dependencies: `(ql:quickload :dependency-name)`
