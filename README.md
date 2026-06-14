# ulf2english

Python port of the Lisp `ulf2english` library. Realizes Unscoped Logical
Forms (ULF) as English sentences via word-form inflection, contraction
handling, and adverbialization rules.

## Setup

Requires the sibling repositories at the expected relative paths:

```
../ulf-lib-python   (provides ulf_py)
../ttt-py
```

Install with uv:

```bash
uv sync
```

The CLiPS `pattern` package must be installed from GitHub (the PyPI stub
lacks `pattern.en`):

```bash
uv pip install --python .venv/bin/python "pattern @ git+https://github.com/clips/pattern.git" --no-deps
# Patch Python 3.12 StopIteration-in-generator bug:
sed -i 's/    raise StopIteration/    return/' .venv/lib/python3.12/site-packages/pattern/text/__init__.py
```

## Running tests

```bash
PYTHONPATH=../ulf-lib-python:../ttt-py .venv/bin/pytest tests/ -v
```

## Usage

```python
from ulf2english import ulf2english
print(ulf2english("(the.d (red.a car.n))"))
```

## License

See LICENSE.
