"""Adjective-to-adverb conversion using the WordNet adverb list.

Port of repos/ulf2english/adverbialize.lisp.
"""
from __future__ import annotations
import json
import os
from functools import lru_cache

_WORDNET_ADV_FILE = os.path.join(
    os.path.dirname(__file__), '..', 'resources', 'wordnet.adv'
)


@lru_cache(maxsize=1)
def _load_adverbs() -> frozenset[str]:
    """Load the WordNet adverb list as an uppercase frozenset."""
    try:
        with open(_WORDNET_ADV_FILE) as f:
            entries = json.load(f)
        return frozenset(e.upper() for e in entries)
    except (FileNotFoundError, json.JSONDecodeError):
        return frozenset()


@lru_cache(maxsize=4096)
def adj2adv(adj: str) -> str:
    """Return the adverb form of *adj* if it exists in WordNet, else *adj*.

    Rules (case-insensitive):
      1. Ends in -ly  → no change
      2. Ends in -y   → replace -y with -ily
      3. Otherwise    → append -ly
    """
    adverbs = _load_adverbs()
    adj_lower = adj.lower()
    if adj_lower.endswith('ly'):
        guess = adj.upper()
    elif adj_lower.endswith('y'):
        guess = (adj[:-1] + 'ily').upper()
    else:
        guess = (adj + 'ly').upper()
    return guess.lower() if guess in adverbs else adj
