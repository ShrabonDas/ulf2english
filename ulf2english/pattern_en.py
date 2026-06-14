"""Wrappers for pattern.en morphology functions.

Port of repos/ulf2english/pattern-en.lisp.
"""
from __future__ import annotations
from functools import lru_cache

# These constants are missing from pattern.en but needed for aspect args.
IMPERFECTIVE = 'imperfective'
PERFECTIVE = 'perfective'

_TENSE_MAP = {'pres': 'present', 'past': 'past', 'cf': 'past'}


def ulf2pen_tense(tense: str) -> str:
    """Map a ULF tense symbol to a pattern.en tense string."""
    t = str(tense).lower()
    if t not in _TENSE_MAP:
        raise ValueError(f"{tense!r} is not a valid ulf tense")
    return _TENSE_MAP[t]


@lru_cache(maxsize=4096)
def pattern_en_conjugate(
    verb: str,
    tense: str = 'present',
    person: int = 3,
    number: str = 'sg',
    mood: str = 'indicative',
    aspect: str = 'imperfective',
    negated: bool = False,
    parse: bool = False,
) -> str:
    """Return the conjugated form of *verb* according to the given parameters.

    Returns a lowercase string (e.g. ``'ran'``, ``'is'``).
    """
    from pattern.en import conjugate as _conjugate
    result = _conjugate(
        verb,
        tense=tense.lower() if isinstance(tense, str) else tense,
        person=person,
        number=number.lower() if isinstance(number, str) else number,
        mood=mood.lower() if isinstance(mood, str) else mood,
        aspect=aspect.lower() if isinstance(aspect, str) else aspect,
        negated=negated,
        parse=parse,
    )
    return (result or verb).lower()


@lru_cache(maxsize=4096)
def pattern_en_pluralize(noun: str, preserve_case: bool = False) -> str:
    """Return the plural form of *noun*."""
    from pattern.en import pluralize as _pluralize
    result = (_pluralize(noun) or noun)
    return result if preserve_case else result.lower()


@lru_cache(maxsize=4096)
def pattern_en_superlative(adj: str) -> str:
    """Return the superlative form of *adj*."""
    from pattern.en import superlative as _superlative
    result = _superlative(adj)
    return (result or adj).lower()


@lru_cache(maxsize=4096)
def pattern_en_comparative(adj: str) -> str:
    """Return the comparative form of *adj*."""
    from pattern.en import comparative as _comparative
    result = _comparative(adj)
    return (result or adj).lower()
