"""Main ULF-to-English generation pipeline.

Port of repos/ulf2english/ulf2english.lisp.

ULF trees are Python tuples; leaves are strings (lowercase) or numbers.
"""
from __future__ import annotations
import re
from functools import lru_cache
from typing import Any

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
from ulf_py.suffix import split_by_suffix, add_suffix, strip_suffix, has_suffix
from ulf_py.lexical import (
    lex_tense_p, lex_coord_p, lex_elided_p, surface_token_p,
    lex_ps_p, lex_rel_noun_p, lex_adjective_p, lex_verb_p,
    lex_aux_p, lex_pasv_p, is_strict_name,
)
from ulf_py.phrasal import (
    verb_p, aux_p, noun_p, adj_p, pred_p, sent_p, term_p,
    plur_term_p, tensed_verb_p, tensed_aux_p, phrasal_sent_op_p,
    advformer_p, mod_a_p, mod_n_p, adv_a_p,
    pasv_lex_verb_p,
)
from ulf_py.search import (
    find_vp_head, replace_vp_head,
    find_np_head, replace_np_head,
    find_ap_head, replace_ap_head,
)
from ulf_py.macro import add_info_to_sub_vars, add_info_to_relativizers

from ttt import (
    apply_rule, apply_rules,
    hide_ttt_ops, unhide_ttt_ops,
    store_pred, register_template_fn,
)

from .pattern_en import (
    pattern_en_conjugate, pattern_en_pluralize,
    pattern_en_superlative, ulf2pen_tense,
)
from .adverbialize import adj2adv

# ---------------------------------------------------------------------------
# Debug flag
# ---------------------------------------------------------------------------
_DEBUG = False


# ---------------------------------------------------------------------------
# Helper predicates not in ulf_py
# ---------------------------------------------------------------------------

def vp_head_p(x: Any) -> bool:
    """True if *x* carries the internal `.vp-head` suffix used mid-pipeline."""
    if not isinstance(x, str):
        return False
    _, sfx = split_by_suffix(x)
    return sfx == 'vp-head'


def tensed_be_p(x: Any) -> bool:
    """True if *x* is a tensed copula: (lex_tense? be.v)."""
    if not isinstance(x, tuple) or len(x) != 2:
        return False
    tense, verb = x
    word, _ = split_by_suffix(verb) if isinstance(verb, str) else (None, None)
    return lex_tense_p(tense) and word == 'be'


def tensed_be_destined_p(x: Any) -> bool:
    """True if *x* is a tensed be-destined or be-to aux: (lex_tense? be-destined.aux-v)."""
    if not isinstance(x, tuple) or len(x) != 2:
        return False
    tense, verb = x
    word, _ = split_by_suffix(verb) if isinstance(verb, str) else (None, None)
    return lex_tense_p(tense) and word in ('be-to', 'be-destined')


def tensed_verbaux_p(x: Any) -> bool:
    """True if *x* is a tensed verb or tensed aux (as an atom)."""
    return lex_tense_p(x) or lex_aux_p(x)


def non_atom_p(x: Any) -> bool:
    return isinstance(x, tuple)


def comma_needing_large_coord_p(ulf: Any) -> bool:
    return (
        isinstance(ulf, tuple)
        and len(ulf) > 3
        and lex_coord_p(ulf[-2])
        and ',' not in ulf
    )


def comma_needing_small_coord_p(ulf: Any) -> bool:
    if not isinstance(ulf, tuple) or len(ulf) != 3:
        return False
    if not lex_coord_p(ulf[1]):
        return False
    if ',' in ulf:
        return False
    un = _vp_head_to_v(ulf)
    return sent_p(un[0]) and sent_p(un[2])


def tensed_aux_or_have_p(x: Any) -> bool:
    """Match (tense aux) or (tense have.v) — head aux for inverted questions."""
    if not isinstance(x, tuple) or len(x) != 2:
        return False
    tense, verb = x
    if not lex_tense_p(tense):
        return False
    return tensed_aux_p(x) or verb == 'have.v'


def tensed_verblex_p(x: Any) -> bool:
    """Match (tense lex_verb) — for exist-there constructions."""
    if not isinstance(x, tuple) or len(x) != 2:
        return False
    tense, verb = x
    return lex_tense_p(tense) and lex_verb_p(verb)


def _peel_adv_a(x: Any) -> Any:
    """If *x* is a tuple ending in (adv-a ...), return *x* without the adv-a.
    Otherwise return *x* unchanged. Matches Lisp's verb? which tolerates a
    trailing adv-a constituent in a verb phrase."""
    if not isinstance(x, tuple) or len(x) < 2:
        return x
    last = x[-1]
    if isinstance(last, tuple) and len(last) >= 1 and last[0] == 'adv-a':
        return x[:-1]
    return x


def verb_or_tensed_verb_p(x: Any) -> bool:
    if verb_p(x) or tensed_verb_p(x):
        return True
    # Lisp's verb? matches VPs like (verb args... (adv-a ...)) where Python's
    # verb_p (TTT-based) returns False. Strip trailing adv-a and retry.
    peeled = _peel_adv_a(x)
    if peeled is not x and (verb_p(peeled) or tensed_verb_p(peeled)):
        return True
    return False


def _is_hole_var(x: Any) -> bool:
    """True if x is a sub-hole variable (*h, *h.adv-a, or their hidden forms)."""
    if not isinstance(x, str):
        return False
    return bool(re.match(r'^\*h(\..+)?$', x)) or bool(re.match(r'^\[\*h(\..+)?\]$', x))


def verb_with_holes_p(x: Any) -> bool:
    """Like verb_p, but also matches VPs whose last element is a hole variable."""
    if verb_p(x):
        return True
    if isinstance(x, tuple) and len(x) > 1 and _is_hole_var(x[-1]):
        return verb_p(x[:-1])
    return False


store_pred('vp_head?', vp_head_p)
store_pred('tensed_be?', tensed_be_p)
store_pred('tensed_be_destined?', tensed_be_destined_p)
store_pred('tensed_aux_or_have?', tensed_aux_or_have_p)
store_pred('tensed_verblex?', tensed_verblex_p)
store_pred('verb_or_tensed_verb?', verb_or_tensed_verb_p)
store_pred('verb_with_holes?', verb_with_holes_p)
store_pred('non_atom?', non_atom_p)
store_pred('comma_needing_large_coord?', comma_needing_large_coord_p)
store_pred('comma_needing_small_coord?', comma_needing_small_coord_p)


# ---------------------------------------------------------------------------
# post_format_ulf_string
# ---------------------------------------------------------------------------

def post_format_ulf_string(s: Any) -> str:
    """Format a ULF atom/string for surface output.

    - Strict names (|John|): strip the pipe characters.
    - |Name|'s: preserve the name, lowercase the suffix (e.g. |John|'s → John's).
    - Otherwise: lowercase, replace '-' and '_' with space.
    """
    sstr = str(s)
    sstr = sstr.strip()
    if is_strict_name(sstr):
        return sstr[1:-1]  # strip pipes
    # Handle |Name|suffix (e.g. |John|'s)
    m = re.match(r'^\|([^|]+)\|(.*)', sstr)
    if m:
        return m.group(1) + m.group(2).lower()
    return sstr.lower().replace('-', ' ').replace('_', ' ')


# ---------------------------------------------------------------------------
# set_of_to_and
# ---------------------------------------------------------------------------

def set_of_to_and(ulf: Any) -> Any:
    """Replace (set-of x … z) with (x … and.cc z)."""
    return unhide_ttt_ops(
        apply_rule(
            ('/', ('set-of', '_+1', '_!2'),
                  ('_+1', 'and.cc', '_!2')),
            hide_ttt_ops(ulf),
        )
    )


# ---------------------------------------------------------------------------
# pluralize!
# ---------------------------------------------------------------------------

def _pluralize_atom(atom: Any) -> Any:
    """Pluralize a single ULF atom."""
    if lex_elided_p(atom):
        return atom
    word, suffix = split_by_suffix(atom)
    if not isinstance(word, str):
        return atom
    if is_strict_name(word):
        plural_word = pattern_en_pluralize(word[1:-1], preserve_case=True)
        return add_suffix('|' + plural_word + '|', suffix)
    plural_word = pattern_en_pluralize(word)
    return add_suffix(plural_word, suffix)


def pluralize(ulf: Any) -> Any:
    """Convert a ULF noun phrase to its plural surface form."""
    if ulf is None:
        return None
    if isinstance(ulf, str) and lex_elided_p(ulf):
        return ulf
    if isinstance(ulf, (str, int, float)):
        return _pluralize_atom(ulf)
    # Compound NP: pluralize the head noun.
    head = find_np_head(ulf)
    if head is None:
        return ulf
    plural_head = _pluralize_atom(head)
    return replace_np_head(ulf, plural_head)


# ---------------------------------------------------------------------------
# Quote handling
# ---------------------------------------------------------------------------

def ulf_quote_p(ulf: Any) -> bool:
    return (isinstance(ulf, tuple) and len(ulf) == 3
            and ulf[0] == '"' and ulf[2] == '"')


def quote2surface(ulf: Any) -> Any:
    if ulf_quote_p(ulf):
        # Return the inner value directly so it stays in the tree as a surface
        # token. add_morphology has already run, so morphology is complete.
        return ulf[1]
    return ulf


def quotes2surface(ulf: Any) -> Any:
    return unhide_ttt_ops(
        apply_rule(
            ('/', 'ulf_quote?', ('quote2surface!', 'ulf_quote?')),
            hide_ttt_ops(ulf),
            max_n=1000,
        )
    )


def _ulf_quote_p_for_ttt(x):
    return ulf_quote_p(x)


store_pred('ulf_quote?', _ulf_quote_p_for_ttt)
register_template_fn('quote2surface!', lambda x: quote2surface(x))


# ---------------------------------------------------------------------------
# Possessive
# ---------------------------------------------------------------------------

def post_poss_p(ulf: Any) -> bool:
    return (isinstance(ulf, tuple) and len(ulf) == 2
            and ulf[0] == 'quote' and ulf[1] == 's')


def post_posses2surface(ulf: Any) -> Any:
    return unhide_ttt_ops(
        apply_rule(
            ('/', 'post_poss?', ('post_poss2surface!', 'post_poss?')),
            hide_ttt_ops(ulf),
            max_n=1000,
        )
    )


store_pred('post_poss?', post_poss_p)
register_template_fn('post_poss2surface!', lambda _x: "'s")


# ---------------------------------------------------------------------------
# Superlatives
# ---------------------------------------------------------------------------

_SUPERLATIVE_SPECIAL = {
    'left.a': 'leftmost.a',
    'right.a': 'rightmost.a',
    'upper.a': 'uppermost.a',
    'lower.a': 'lowermost.a',
}


def lex_superlative(ulf: Any) -> Any:
    """Convert an adjective to its superlative form."""
    if ulf in _SUPERLATIVE_SPECIAL:
        return _SUPERLATIVE_SPECIAL[ulf]
    if not lex_adjective_p(ulf):
        return ulf
    word, suffix = split_by_suffix(ulf)
    return add_suffix(pattern_en_superlative(word), suffix)


def ap_superlative(apulf: Any) -> Any:
    """Convert an AP to its superlative form."""
    head = find_ap_head(apulf)
    if head is None:
        return ('most', apulf)
    sup_head = lex_superlative(head)
    return replace_ap_head(apulf, sup_head)


# ---------------------------------------------------------------------------
# Tense and inflection helpers
# ---------------------------------------------------------------------------

def add_tense(ulf: Any) -> Any:
    """Apply tense morphology to (tense verb/aux) pairs.

    Lisp-faithful: when the second element matches `verb?` or `aux?` but is
    a compound (e.g. `(BE.V FRUSTRATED.V)` produced by PASV expansion),
    Lisp's `add-tense!` crashes on `(symbol-package verb)`. Raise the same
    failure here so `sample_ulf_from_seed` (which now catches ulf2english
    failures inline) sees the matching NIL result.
    """
    if (not isinstance(ulf, tuple) or len(ulf) != 2):
        return ulf
    tense, verb = ulf
    if not lex_tense_p(tense):
        return ulf
    if not (verb_p(verb) or aux_p(verb)):
        return ulf
    if not isinstance(verb, str):
        # Matches Lisp's behavior: `(symbol-package verb)` raises TYPE-ERROR
        # when verb is a list (e.g. (BE.V FRUSTRATED.V) after PASV expansion).
        raise TypeError(
            f'add_tense: expected verb to be a symbol, got compound {verb!r}'
        )
    word, suffix = split_by_suffix(verb)
    if not isinstance(word, str):
        return ulf
    conjugated = _conjugate_word(word, suffix, tense)
    new_suffix = 'vp-head' if suffix == 'v' else suffix
    return add_suffix(conjugated, new_suffix)


def _conjugate_word(word: str, suffix: Any, tense: Any) -> str:
    """Conjugate *word* with *tense*, handling special cases."""
    if word == 'were':
        return 'were'
    if word == 'would':
        return 'would'
    if word == 'could':
        return 'could'
    if word == 'should':
        return 'should'
    if word == 'will' and str(tense).lower() in ('past', 'cf') and suffix in ('aux', 'aux-s', 'aux-v'):
        return 'would'
    if word == 'forsee' and str(tense).lower() in ('past', 'cf'):
        return 'foresaw'
    if word == 'leave' and str(tense).lower() in ('past', 'cf'):
        return 'left'
    # be-to / be-destined: strip the -to/-destined part
    if word in ('be-to', 'be-destined'):
        word = 'be'
    # Counterfactual 'be' always uses 'were' (past subjunctive)
    if word == 'be' and str(tense).lower() == 'cf':
        return 'were'
    if not surface_token_p(add_suffix(word, suffix) if suffix else word):
        return word  # {be}.v etc.
    pen_tense = ulf2pen_tense(tense)
    return pattern_en_conjugate(word, tense=pen_tense)


def dumb_ppart(word: str) -> str:
    """Simple past-participle heuristic: append -d or -ed."""
    if not isinstance(word, str):
        return word
    if word.endswith('e') or word.endswith('E'):
        return word + 'd'
    return word + 'ed'


def verb_to_past_participle(verb: Any) -> Any:
    return _verb_to_participle(verb, 'past')


def verb_to_present_participle(verb: Any) -> Any:
    return _verb_to_participle(verb, 'present')


def _is_infinitive(verb: Any) -> bool:
    if not isinstance(verb, str):
        return False
    word, suffix = split_by_suffix(verb)
    if not isinstance(word, str):
        return False
    conjugated = pattern_en_conjugate(word, tense='infinitive')
    return conjugated == word.lower()


def _verb_to_participle(verb: Any, part_type: str) -> Any:
    """Convert *verb* to participle form, only if it is already in infinitive form."""
    if not (isinstance(verb, str) and verb_p(verb) and _is_infinitive(verb)):
        return verb
    word, suffix = split_by_suffix(verb)
    if not isinstance(word, str):
        return verb
    if word == 'forsee' and part_type == 'past':
        return add_suffix('foreseen', suffix)
    if word == 'leave' and part_type == 'past':
        return add_suffix('left', suffix)
    if part_type == 'present':
        conjugated = pattern_en_conjugate(word, tense='present', aspect='progressive')
    else:
        # Past participle: pattern.en uses tense='past', aspect='progressive'
        conjugated = pattern_en_conjugate(word, tense='past', aspect='progressive')
    return add_suffix(conjugated, suffix)


def pasv2surface(ulf: Any) -> Any:
    """Convert (pasv verb) to (be.v past-participle-verb)."""
    if not isinstance(ulf, tuple) or len(ulf) != 2:
        return ulf
    if ulf[0] == 'pasv' and verb_p(ulf[1]):
        return ('be.v', verb_to_past_participle(ulf[1]))
    if lex_tense_p(ulf[0]):
        tenseless = pasv2surface(ulf[1])
        if isinstance(tenseless, tuple) and len(tenseless) == 2:
            return ((ulf[0], tenseless[0]), tenseless[1])
    return ulf


def vp_to_participle(vp: Any, part_type: str = None) -> Any:
    """Convert the head verb of *vp* to participle form."""
    # Strict verb_p misses verbs with trailing adv-a (e.g. "approach you (adv-a ...)").
    # Use the lenient verb_or_tensed_verb_p which peels trailing adv-a.
    if not (verb_p(vp) or verb_or_tensed_verb_p(vp)):
        return vp
    # If the VP has a trailing adv-a, work on the verb portion only.
    if isinstance(vp, tuple) and len(vp) >= 2:
        last = vp[-1]
        if isinstance(last, tuple) and len(last) >= 1 and last[0] == 'adv-a':
            inner = vp_to_participle(vp[:-1], part_type)
            return inner + (last,) if isinstance(inner, tuple) else (inner, last)
    head = find_vp_head(vp)
    if head is None:
        return vp

    if part_type == 'present':
        participle = verb_to_present_participle(head)
    elif part_type == 'past':
        if isinstance(head, str):
            participle = verb_to_past_participle(head)
        elif pasv_lex_verb_p(head):
            participle = verb_to_past_participle(head[1])
        else:
            return vp  # can't make past participle
    else:
        # Default: present for plain verbs, past for (pasv verb)
        if isinstance(head, str):
            participle = verb_to_present_participle(head)
        elif pasv_lex_verb_p(head):
            participle = verb_to_past_participle(head[1])
        else:
            return vp
    return replace_vp_head(vp, participle)


def conjugate_infinitive(verb: Any) -> Any:
    if not isinstance(verb, str):
        return verb
    word, suffix = split_by_suffix(verb)
    if not isinstance(word, str):
        return verb
    conjugated = pattern_en_conjugate(word, tense='infinitive')
    return add_suffix(conjugated, suffix)


# ---------------------------------------------------------------------------
# Subject/object pronoun conversion
# ---------------------------------------------------------------------------

_OBJ_TO_SUBJ = {
    'me.pro': 'i.pro', 'us.pro': 'we.pro',
    'her.pro': 'she.pro', 'him.pro': 'he.pro',
    'them.pro': 'they.pro', 'whom.pro': 'who.pro',
}
_SUBJ_TO_OBJ = {
    'i.pro': 'me.pro', 'we.pro': 'us.pro',
    'she.pro': 'her.pro', 'he.pro': 'him.pro',
    'they.pro': 'them.pro', 'whom.pro': 'who.pro',
}


def term_to_subj(term: Any) -> Any:
    if isinstance(term, str):
        return _OBJ_TO_SUBJ.get(term.lower(), term)
    return term


def term_to_obj(term: Any) -> Any:
    if isinstance(term, str):
        return _SUBJ_TO_OBJ.get(term.lower(), term)
    return term


# ---------------------------------------------------------------------------
# Conjugate VP head
# ---------------------------------------------------------------------------

def subj2person(subj: Any) -> int:
    if not isinstance(subj, str):
        return 3
    s = subj.lower()
    # Strip implicit-pronoun braces ({you}.pro → you.pro)
    s = re.sub(r'^\{([^}]+)\}(\..*)?$', lambda m: m.group(1) + (m.group(2) or ''), s)
    if s in ('i.pro', 'me.pro', 'we.pro', 'us.pro'):
        return 1
    if s in ('you.pro', 'ye.pro'):
        return 2
    return 3


def conjugate_vp_head(vp: Any, subj: Any) -> Any:
    """Conjugate the head of *vp* to agree with *subj* in number and person."""
    # Handle coordinated VP
    if isinstance(vp, tuple) and any(lex_coord_p(x) for x in vp):
        return tuple(
            x if lex_coord_p(x) else conjugate_vp_head(x, subj)
            for x in vp
        )

    number = 'pl' if plur_term_p(subj) else 'sg'
    person = subj2person(subj)

    head = find_vp_head(vp)
    if head is None:
        return vp

    # Determine tense and lex verb from the head
    if tensed_verb_p(head) or tensed_aux_p(head):
        if not isinstance(head, tuple) or len(head) < 2:
            return vp
        tense = head[0]
        lex_verb = head[1]
    else:
        tense = None
        lex_verb = head

    if not isinstance(lex_verb, str):
        return vp

    word, suffix = split_by_suffix(lex_verb)
    if not isinstance(word, str):
        return vp

    # Normalise be-destined/be-to → be, but track origin for cf subjunctive
    is_be_destined = word in ('be-to', 'be-destined')
    if is_be_destined:
        word = 'be'

    # cf + be-destined/be-to always uses 'were' (subjunctive inversion),
    # regardless of person/number.  Plain (cf be.v) conjugates normally → 'was'.
    if is_be_destined and tense is not None and str(tense).lower() == 'cf':
        new_head = add_suffix('were', 'vp-head')
        return replace_vp_head(vp, new_head)

    conjugated = _conjugate_vp_word(word, suffix, tense, number, person)
    new_head = add_suffix(conjugated, 'vp-head')
    return replace_vp_head(vp, new_head)


def _conjugate_vp_word(word: str, suffix: Any, tense: Any,
                        number: str, person: int) -> str:
    if word == 'were':
        return 'were'
    if word == 'would':
        return 'would'
    if word == 'could':
        return 'could'
    if word == 'should':
        return 'should'
    if (word == 'will'
            and tense is not None
            and str(tense).lower() in ('past', 'cf')
            and suffix in ('aux', 'aux-s', 'aux-v')):
        return 'would'
    if word == 'forsee' and tense is not None and str(tense).lower() in ('past', 'cf'):
        return 'foresaw'
    if word == 'leave' and tense is not None and str(tense).lower() in ('past', 'cf'):
        return 'left'
    # Non-surface tokens (e.g. {be}.v) stay as-is
    if not surface_token_p(add_suffix(word, suffix) if suffix else word):
        return word
    if tense is not None:
        pen_tense = ulf2pen_tense(tense)
        return pattern_en_conjugate(word, tense=pen_tense, number=number, person=person)
    return pattern_en_conjugate(word, number=number, person=person)


# ---------------------------------------------------------------------------
# Adverbialization
# ---------------------------------------------------------------------------

def adverbialize_adj_head(ap: Any) -> Any:
    """Adverbialize the head adjective of an AP."""
    head = find_ap_head(ap)
    if head is None:
        return ap
    word, suffix = split_by_suffix(head)
    if not isinstance(word, str):
        return ap
    wordstr = word.replace('_', ' ')
    advdstr = adj2adv(wordstr).replace(' ', '_')
    advd = add_suffix(advdstr, suffix)
    return replace_ap_head(ap, advd)


# ---------------------------------------------------------------------------
# VP helpers for prog/perf
# ---------------------------------------------------------------------------

def prog2be(proginst: Any) -> Any:
    """Substitute 'be.v' for 'prog' in *proginst*."""
    return _subst('prog', 'be.v', proginst)


def perf2have(perfinst: Any) -> Any:
    """Substitute 'have.v' for 'perf' in *perfinst*."""
    return _subst('perf', 'have.v', perfinst)


def _subst(old: Any, new: Any, tree: Any) -> Any:
    if tree == old:
        return new
    if isinstance(tree, tuple):
        return tuple(_subst(old, new, item) for item in tree)
    return tree


# ---------------------------------------------------------------------------
# VP participle template functions
# ---------------------------------------------------------------------------

def vp_to_present_participle(vp: Any) -> Any:
    return vp_to_participle(vp, 'present')


def vp_to_past_participle(vp: Any) -> Any:
    return vp_to_participle(vp, 'past')


# ---------------------------------------------------------------------------
# vp_head_to_v  (helper for comma_needing_small_coord_p)
# ---------------------------------------------------------------------------

def _vp_head_to_v(ulf: Any) -> Any:
    if isinstance(ulf, str):
        word, sfx = split_by_suffix(ulf)
        if sfx == 'vp-head':
            return add_suffix(word, 'v')
        return ulf
    if isinstance(ulf, tuple):
        return tuple(_vp_head_to_v(x) for x in ulf)
    return ulf


# ---------------------------------------------------------------------------
# Comma insertion helpers
# ---------------------------------------------------------------------------

def _add_comma_to_coord(x: tuple) -> tuple:
    result = [x[0]]
    items = list(x[1:])
    acc = []
    i = 0
    while i < len(items):
        if lex_coord_p(items[i]) and i + 1 < len(items):
            acc.append(items[i + 1])
            acc.append(items[i])
            acc.append(',')
            i += 2
        else:
            acc.append(items[i])
            acc.append(',')
            i += 1
    return tuple(result + acc)


# ---------------------------------------------------------------------------
# Relational nouns
# ---------------------------------------------------------------------------

def unrel_noun(ulf: Any) -> Any:
    """Strip the relational part from a relational noun (e.g. top-of.n → top.n)."""
    if not isinstance(ulf, str):
        return ulf
    word, suffix = split_by_suffix(ulf)
    if not isinstance(word, str) or not word.endswith('-of'):
        return ulf
    base = word[:-3]  # strip '-of'
    return add_suffix(base, suffix)


def relational_nouns_to_surface(ulf: Any) -> Any:
    """Convert (rel-noun *ref/*S) to (bare-noun) by stripping -of and dropping the ref."""
    return unhide_ttt_ops(
        apply_rules(
            [('/',
              ('lex_rel_noun?', ('!', '[*s]', '[*ref]')),
              ('unrel_noun!', 'lex_rel_noun?'))],
            hide_ttt_ops(ulf),
            max_n=500,
            rule_order=':slow-forward',
        )
    )


register_template_fn('unrel_noun!', lambda x: unrel_noun(x))


def contextual_preprocess(ulf: Any) -> Any:
    return relational_nouns_to_surface(ulf)


# ---------------------------------------------------------------------------
# Register TTT template functions
# ---------------------------------------------------------------------------

register_template_fn('pluralize!', lambda x: pluralize(x))
register_template_fn('add_tense!', lambda x: add_tense(x))
register_template_fn('pasv2surface!', lambda x: pasv2surface(x))
register_template_fn('vp_to_participle!', lambda x: vp_to_participle(x))
register_template_fn('vp_to_past_participle!', lambda x: vp_to_past_participle(x))
register_template_fn('vp_to_present_participle!', lambda x: vp_to_present_participle(x))
register_template_fn('lex_superlative!', lambda x: lex_superlative(x))
register_template_fn('ap_superlative!', lambda x: ap_superlative(x))
register_template_fn('adverbialize_adj_head!', lambda x: adverbialize_adj_head(x))
register_template_fn('prog2be!', lambda x: prog2be(x))
register_template_fn('perf2have!', lambda x: perf2have(x))
register_template_fn('term_to_subj!', lambda x: term_to_subj(x))
register_template_fn('conjugate_vp_head!', lambda vp, subj: conjugate_vp_head(vp, subj))
register_template_fn('add_comma_to_coord!', lambda x: _add_comma_to_coord(x))


# ---------------------------------------------------------------------------
# Morphology TTT rules
# ---------------------------------------------------------------------------

# (/ (plur _!1) (pluralize! _!1))
_PLUR2SURFACE = ('/', ('plur', '_!1'), ('pluralize!', '_!1'))

# (/ ((lex_tense? _!1)) (add_tense! (lex_tense? _!1)))
_TENSE2SURFACE = ('/', ('lex_tense?', '_!1'), ('add_tense!', ('lex_tense?', '_!1')))

def _tensed_pasv_p(x: Any) -> bool:
    if not isinstance(x, tuple) or len(x) != 2:
        return False
    return lex_tense_p(x[0]) and isinstance(x[1], tuple) and len(x[1]) == 2 and x[1][0] == 'pasv'

def _pasv_p(x: Any) -> bool:
    return isinstance(x, tuple) and len(x) == 2 and x[0] == 'pasv'

store_pred('tensed_pasv?', _tensed_pasv_p)
store_pred('pasv_expr?', _pasv_p)

# (/ (tense (pasv verb)) (pasv2surface! (tense (pasv verb))))
_TENSED_PASV2SURFACE = (
    '/',
    'tensed_pasv?',
    ('pasv2surface!', 'tensed_pasv?'),
)

# (/ (pasv verb) (pasv2surface! (pasv verb)))
_PASV2SURFACE = (
    '/',
    'pasv_expr?',
    ('pasv2surface!', 'pasv_expr?'),
)

# (/ (term? (*1 phrasal_sent_op?) pred? (*2 phrasal_sent_op?))
#    ((term_to_subj! term?) *1 (conjugate_vp_head! pred? term?) *2))
_TENSE_N_NUMBER2SURFACE = (
    '/',
    ('term?', ('*1', 'phrasal_sent_op?'), 'pred?', ('*2', 'phrasal_sent_op?')),
    (('term_to_subj!', 'term?'), '*1', ('conjugate_vp_head!', 'pred?', 'term?'), '*2'),
)

# Inverted be-destined/be-to: inserts 'to' before the main verb
# e.g. ((cf be-destined.aux-v) he.pro leave.v) -> (were.vp-head he to leave.v)
_INV_BE_DESTINED2SURFACE = (
    '/',
    ('tensed_be_destined?', ('*1', 'phrasal_sent_op?'), 'term?',
     ('*2', 'phrasal_sent_op?'), 'verb?'),
    (('conjugate_vp_head!', 'tensed_be_destined?', 'term?'), '*1',
     ('term_to_subj!', 'term?'), '*2', 'to', 'verb?'),
)

# Inverted copula: (tensed_be? *1 term? *2 pred? *3)
_INV_COPULA_TENSE_N_NUMBER2SURFACE = (
    '/',
    ('tensed_be?', ('*1', 'phrasal_sent_op?'), 'term?',
     ('*2', 'phrasal_sent_op?'), 'pred?', ('*3', 'phrasal_sent_op?')),
    (('conjugate_vp_head!', 'tensed_be?', 'term?'), '*1',
     ('term_to_subj!', 'term?'), '*2', 'pred?', '*3'),
)

# Inverted aux: (tensed_aux_or_have? *1 term? *2 verb_with_holes? _*3)
_INV_AUX_TENSE_N_NUMBER2SURFACE = (
    '/',
    ('tensed_aux_or_have?',
     ('*1', 'phrasal_sent_op?'), 'term?', ('*2', 'phrasal_sent_op?'),
     'verb_with_holes?', '_*3'),
    (('conjugate_vp_head!', 'tensed_aux_or_have?', 'term?'),
     '*1', ('term_to_subj!', 'term?'), '*2', 'verb_with_holes?', '_*3'),
)

# there.pro (tensed_verblex? *1 term? *2)
_EXIST_THERE2SURFACE = (
    '/',
    ('there.pro',
     ('tensed_verblex?',
      ('*1', 'phrasal_sent_op?'), 'term?', ('*2', 'phrasal_sent_op?'))),
    ('there.pro',
     (('conjugate_vp_head!', 'tensed_verblex?', 'term?'),
      '*1', 'term?', '*2')),
)

# inverted exist-there: (tensed_verblex? there.pro *1 term? *2)
_INV_EXIST_THERE2SURFACE = (
    '/',
    ('tensed_verblex?',
     'there.pro', ('*1', 'phrasal_sent_op?'), 'term?', ('*2', 'phrasal_sent_op?')),
    (('conjugate_vp_head!', 'tensed_verblex?', 'term?'),
     'there.pro', '*1', 'term?', '*2'),
)

# (/ (what.pro *1 (tensed_be? *2 (= term?)))
#    (what.pro *1 ((conjugate_vp_head! tensed_be? term?) *2 (= term?))))
_SIMPLE_WHAT_IS2SURFACE = (
    '/',
    ('what.pro', ('*1', 'phrasal_sent_op?'),
     ('tensed_be?', ('*2', 'phrasal_sent_op?'), ('=', 'term?'))),
    ('what.pro', '*1',
     (('conjugate_vp_head!', 'tensed_be?', 'term?'), '*2', ('=', 'term?'))),
)

# (/ (most-n lex_adjective? noun?) ((lex_superlative! lex_adjective?) noun?))
_MOST_N_MORPH = (
    '/',
    ('most-n', 'lex_adjective?', 'noun?'),
    (('lex_superlative!', 'lex_adjective?'), 'noun?'),
)

# (/ (most adj? *1) ((ap_superlative! adj?) *1))
_MOST_MORPH = (
    '/',
    ('most', 'adj?', ('*1', 'phrasal_sent_op?')),
    (('ap_superlative!', 'adj?'), '*1'),
)

# prog handling — use named predicate as binding key for TTT
_PROG2SURFACE = (
    '/',
    ('prog_or_tensed_prog?', ('*1', 'phrasal_sent_op?'), 'verb?'),
    (('prog2be!', 'prog_or_tensed_prog?'), '*1',
     ('vp_to_present_participle!', 'verb?')),
)

_INV_PROG2SURFACE = (
    '/',
    ('prog_or_tensed_prog?',
     ('*1', 'phrasal_sent_op?'), 'term?',
     ('*2', 'phrasal_sent_op?'), 'verb_with_holes?', '_*3'),
    (('prog2be!', 'prog_or_tensed_prog?'),
     '*1', 'term?', '*2',
     ('vp_to_present_participle!', 'verb_with_holes?'), '_*3'),
)

# perf handling — use named predicate as binding key for TTT
_PERF2SURFACE = (
    '/',
    ('perf_or_tensed_perf?', ('*1', 'phrasal_sent_op?'), 'verb?'),
    (('perf2have!', 'perf_or_tensed_perf?'), '*1',
     ('vp_to_past_participle!', 'verb?')),
)

_INV_PERF2SURFACE = (
    '/',
    ('perf_or_tensed_perf?',
     ('*1', 'phrasal_sent_op?'), 'term?',
     ('*2', 'phrasal_sent_op?'), 'verb_with_holes?', '_*3'),
    (('perf2have!', 'perf_or_tensed_perf?'),
     '*1', 'term?', '*2',
     ('vp_to_past_participle!', 'verb_with_holes?'), '_*3'),
)

# participles
def _n_preds_type_p(x: Any) -> bool:
    return x in ('n+preds', 'np+preds', 'n+post')

def _mod_type_p(x: Any) -> bool:
    return x in ('mod-n', 'mod-a')

store_pred('n_preds_type?', _n_preds_type_p)
store_pred('mod_type?', _mod_type_p)

_PARTICIPLE_FOR_POST_MOD = (
    '/',
    ('n_preds_type?', '_!2', '_*3', 'verb_or_tensed_verb?', '_*5'),
    ('n_preds_type?', '_!2', '_*3', ('vp_to_participle!', 'verb_or_tensed_verb?'), '_*5'),
)

_PARTICIPLE_FOR_MOD_X = (
    '/',
    ('mod_type?', 'verb?'),
    ('mod_type?', ('vp_to_participle!', 'verb?')),
)

_PARTICIPLE_FOR_ADV_A = (
    '/',
    ('adv-a', 'verb?'),
    ('adv-a', ('vp_to_participle!', 'verb?')),
)

_PRES_PART_FOR_KA = (
    '/',
    ('ka', 'verb?'),
    ('ka', ('vp_to_present_participle!', 'verb?')),
)

_ADJ2ADV = (
    '/',
    ('advformer?', 'adj?'),
    ('advformer?', ('adverbialize_adj_head!', 'adj?')),
)


# Store predicates needed for TTT rules
store_pred('prog?', lambda x: x == 'prog')
store_pred('perf?', lambda x: x == 'perf')

def _prog_or_tensed_prog_p(x: Any) -> bool:
    return (x == 'prog'
            or (isinstance(x, tuple) and len(x) == 2
                and lex_tense_p(x[0]) and x[1] == 'prog'))

def _perf_or_tensed_perf_p(x: Any) -> bool:
    return (x == 'perf'
            or (isinstance(x, tuple) and len(x) == 2
                and lex_tense_p(x[0]) and x[1] == 'perf'))

store_pred('prog_or_tensed_prog?', _prog_or_tensed_prog_p)
store_pred('perf_or_tensed_perf?', _perf_or_tensed_perf_p)
store_pred('tensed_aux?', tensed_aux_p)
store_pred('tensed_verb?', tensed_verb_p)
store_pred('lex_verb?', lex_verb_p)
store_pred('lex_tense?', lex_tense_p)
store_pred('lex_adjective?', lex_adjective_p)
store_pred('lex_coord?', lex_coord_p)
store_pred('lex_ps?', lex_ps_p)
store_pred('lex_rel_noun?', lex_rel_noun_p)
store_pred('verb?', verb_p)
store_pred('aux?', aux_p)
store_pred('noun?', noun_p)
store_pred('adj?', adj_p)
store_pred('pred?', pred_p)
store_pred('sent?', sent_p)
store_pred('term?', term_p)
store_pred('phrasal_sent_op?', phrasal_sent_op_p)
store_pred('advformer?', advformer_p)


def add_morphology(ulf: Any) -> Any:
    """Apply all morphological transformations via TTT rules."""
    hidden = hide_ttt_ops(ulf)
    result = apply_rules(
        [
            # prog/perf first (order matters)
            _PROG2SURFACE,
            _INV_PROG2SURFACE,
            _PERF2SURFACE,
            _INV_PERF2SURFACE,
            # participles
            _PARTICIPLE_FOR_POST_MOD,
            _PARTICIPLE_FOR_ADV_A,
            _PARTICIPLE_FOR_MOD_X,
            _PRES_PART_FOR_KA,
            # adj → adv
            _ADJ2ADV,
            # passive
            _TENSED_PASV2SURFACE,
            _PASV2SURFACE,
            # tense + number agreement
            _SIMPLE_WHAT_IS2SURFACE,
            _TENSE_N_NUMBER2SURFACE,
            _INV_BE_DESTINED2SURFACE,
            _INV_COPULA_TENSE_N_NUMBER2SURFACE,
            _INV_AUX_TENSE_N_NUMBER2SURFACE,
            _EXIST_THERE2SURFACE,
            _INV_EXIST_THERE2SURFACE,
            # fallback tense
            _TENSE2SURFACE,
            # plural
            _PLUR2SURFACE,
            # superlatives
            _MOST_N_MORPH,
            _MOST_MORPH,
        ],
        hidden,
        max_n=1000,
        rule_order=':slow-forward',
        rule_depth=':deepest',
    )
    return unhide_ttt_ops(result)


# ---------------------------------------------------------------------------
# String post-processing
# ---------------------------------------------------------------------------

def capitalize_first(s: str) -> str:
    if not s:
        return s
    return s[0].upper() + s[1:]


def capitalize_i(s: str) -> str:
    return re.sub(r'\bi\b', 'I', s)


_POST_PROCESSED_EQUIVS = [
    (r'(?i)at which\b', 'when'),
    (r'(?i)at time which\b', 'when'),
    (r'(?i)on which\b', 'where'),
    (r'(?i)at what place\b', 'where'),
    (r'(?i)at which place\b', 'where'),
    (r'(?i)at loc which\b', 'where'),
    (r'(?i)at what time\b', 'when'),
    (r'(?i)at which time\b', 'when'),
    (r'(?i)in what way\b', 'how'),
    (r'(?i)in which way\b', 'how'),
    (r'(?i)on what place\b', 'whereon'),
    (r'(?i)on which place\b', 'whereon'),
    (r'(?i)on loc which\b', 'whereon'),
    (r'(?i)what em\b', 'what'),
    (r'(?i)how em\b', 'how'),
    (r'\bany person\b', 'whoever'),
    (r'\bany one\b', 'whoever'),
    (r'\bany thing\b', 'whatever'),
    (r'\bany place\b', 'wherever'),
]


def apply_post_processed_equivalencies(s: str) -> str:
    for pattern, replacement in _POST_PROCESSED_EQUIVS:
        s = re.sub(pattern, replacement, s)
    return s


def merge_det_thing_combos(tokens: list) -> list:
    """Merge 'any'/'no'/'every' + 'one'/'thing' into a single token."""
    if not tokens:
        return tokens
    rec = merge_det_thing_combos(tokens[1:])
    cur = tokens[0]
    top = rec[0] if rec else None
    if (top is not None
            and str(cur).lower() in ('any', 'no', 'every')
            and str(top).lower() in ('one', 'thing')):
        return [str(cur) + str(top)] + rec[1:]
    return [cur] + rec


def remove_precomma_spaces(tokens: list) -> list:
    """Merge commas with the preceding word."""
    if not tokens:
        return tokens
    rec = remove_precomma_spaces(tokens[1:])
    cur = tokens[0]
    top = rec[0] if rec else None
    if top == ',':
        return [str(cur) + ','] + rec[1:]
    return [cur] + rec


# ---------------------------------------------------------------------------
# Extract punctuation
# ---------------------------------------------------------------------------

def extract_punctuation(ulf: Any) -> str:
    if isinstance(ulf, tuple) and len(ulf) > 1:
        if ulf[0] == 'sub':
            return extract_punctuation(ulf[2]) if len(ulf) > 2 else '.'
        if ulf[0] == 'rep':
            return extract_punctuation(ulf[1]) if len(ulf) > 1 else '.'
        last = ulf[-1]
        if last in ('?', '[?]'):
            return '?'
        if last == '!':
            return '!'
        if last == '.?':
            return '?'
    return '.'


# ---------------------------------------------------------------------------
# Comma insertion
# ---------------------------------------------------------------------------

_INSERT_COMMA_RULES = [
    # flat ps: (lex_ps? expr1 expr2) → (lex_ps? expr1 , expr2)
    ('/', ('lex_ps?', ('!', 'non_atom?', '~', ','), ('!', 'non_atom?', '~', ',')),
     ('lex_ps?', ('!', 'non_atom?', '~', ','), ',', ('!', 'non_atom?', '~', ','))),
    # ps first: ((lex_ps? _!1) _!2) → ((lex_ps? _!1) , _!2)
    ('/', (('lex_ps?', '_!1'), '_!2'), (('lex_ps?', '_!1'), ',', '_!2')),
    # ps second: _!1 *2 (lex_ps? _!3) → _!1 *2 , (lex_ps? _!3)
    ('/', ('_!1', ('*2', '~', ','), ('lex_ps?', '_!3')),
     ('_!1', '*2', ',', ('lex_ps?', '_!3'))),
    # ps interleaved
    ('/', ('_!1', ('*2', '~', ','), ('lex_ps?', '_!3'), '_+4'),
     ('_!1', '*2', ',', ('lex_ps?', '_!3'), ',', '_+4')),
    # large coord
    ('/', ('!', 'comma_needing_large_coord?'),
     ('add_comma_to_coord!', ('!', 'comma_needing_large_coord?'))),
    # small coord (sentence-level)
    ('/', ('!', 'comma_needing_small_coord?'),
     ('add_comma_to_coord!', ('!', 'comma_needing_small_coord?'))),
]


def insert_commas(ulf: Any) -> Any:
    return unhide_ttt_ops(
        apply_rules(
            _INSERT_COMMA_RULES,
            hide_ttt_ops(ulf),
            max_n=1000,
            rule_order=':slow-forward',
        )
    )


# ---------------------------------------------------------------------------
# atom2str  (gute:atom2str equivalent)
# ---------------------------------------------------------------------------

def _atom2str(x: Any) -> str:
    """Convert a ULF atom to its string representation."""
    if isinstance(x, str):
        return x
    return str(x)


# ---------------------------------------------------------------------------
# Main pipeline stages
# ---------------------------------------------------------------------------

def _only_surface_tokens(flat: list) -> list:
    """Keep only atoms that correspond to surface tokens."""
    result = []
    for x in flat:
        if isinstance(x, (str, int, float)) and surface_token_p(x):
            result.append(x)
    return result


def _flatten(ulf: Any) -> list:
    """Flatten a nested ULF tuple into a list of leaves."""
    if isinstance(ulf, tuple):
        result = []
        for item in ulf:
            result.extend(_flatten(item))
        return result
    return [ulf]


_ULF2ENGLISH_STAGES = [
    ('Set-of to and.cc',               set_of_to_and),
    ('Add type/plurality to sub vars',  add_info_to_sub_vars),
    ('Add info to relativizers',        add_info_to_relativizers),
    ('Contextual preprocess',           contextual_preprocess),
    ('Adding morphology',               add_morphology),
    # comma insertion handled separately (gated by add_commas flag)
    ('Handle quotes',                   quotes2surface),
    ('Handle post-nominal possessive',  post_posses2surface),
]

_ULF2ENGLISH_FINAL_STAGES = [
    ('Only surface tokens',  lambda x: _only_surface_tokens(_flatten(x))),
    ('Stringify',            lambda x: [_atom2str(t) for t in x]),
    ('Strip suffixes',       lambda x: [strip_suffix(t) if isinstance(t, str) else str(t)
                                        for t in x]),
    ('Post-format',          lambda x: [post_format_ulf_string(t) for t in x]),
    ('Merge det-thing',      merge_det_thing_combos),
    ('Merge commas',         remove_precomma_spaces),
    ('Glue',                 lambda x: ' '.join(str(t) for t in x)),
]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_PIPE_SUFFIX_RE = re.compile(r'^\|(.+\.[a-zA-Z][a-zA-Z0-9-]*)\|$')


def _normalize_ulf_case(ulf: Any) -> Any:
    """Lowercase non-pipe-quoted atoms — mirrors Lisp's case-insensitive symbols.

    Lisp's reader uppercases symbols by default; pipe-quoted atoms preserve case
    (`|Cole's Axiom|`). Python uses lowercase strings as the canonical form for
    predicates (`'prog'`, `'be.v'`).

    Pipe-stripping rule: when a pipe-quoted atom's interior has a ULF suffix
    (`|South.N|`, `|run.V|`), strip the pipes — Lisp prints these forms with
    pipes (because the `.` is non-trivial-symbol-char in Lisp) but the Python
    sampler emits them without pipes. Stripping makes them match the Python
    form so they flow through the same downstream code paths (verb_p, noun_p,
    suffix-stripping for print).

    Pipe-quoted atoms WITHOUT a suffix (`|Cole's Axiom|`, `|"|`, `|'S|`) are
    preserved as-is — these are strict-name-style atoms that ulf2english's
    post-formatting handles by stripping pipes specifically.
    """
    if isinstance(ulf, tuple):
        return tuple(_normalize_ulf_case(x) for x in ulf)
    if isinstance(ulf, str):
        if len(ulf) >= 2 and ulf.startswith('|') and ulf.endswith('|'):
            m = _PIPE_SUFFIX_RE.match(ulf)
            if m:
                # Lisp prints symbols like |City.N|, |run.V| with pipes because
                # '.' is a non-trivial char. The symbol itself is case-insensitive
                # at the Lisp level (the reader uppercases). Python's downstream
                # predicates and pattern.en morphology expect lowercase, so
                # lowercase the whole pipe-stripped result.
                return m.group(1).lower()
            return ulf
        return ulf.lower()
    return ulf


def ulf2english(
    inulf: Any,
    add_punct: bool = True,
    capitalize_front: bool = True,
    add_commas: bool = False,
) -> str:
    """Convert a ULF formula to an English surface string.

    Parameters
    ----------
    inulf:
        A ULF formula represented as nested Python tuples with string/int leaves.
    add_punct:
        Append sentence-final punctuation derived from the ULF.
    capitalize_front:
        Capitalize the first character of the output.
    add_commas:
        Insert commas for sentence boundaries and coordination.
    """
    ulf = _normalize_ulf_case(inulf)
    punct = extract_punctuation(ulf)

    # Run the main transformation stages.
    for desc, fn in _ULF2ENGLISH_STAGES:
        ulf = fn(ulf)
        if _DEBUG:
            print(f'{desc}: {ulf!r}')

    # Comma insertion is gated.
    if add_commas:
        ulf = insert_commas(ulf)
        if _DEBUG:
            print(f'Insert commas: {ulf!r}')

    # Run the final stringify stages.
    result = ulf
    for desc, fn in _ULF2ENGLISH_FINAL_STAGES:
        result = fn(result)
        if _DEBUG:
            print(f'{desc}: {result!r}')

    # result is now a string
    assert isinstance(result, str)

    # Post-process the string.
    result = apply_post_processed_equivalencies(result)
    # Strip leading/trailing whitespace (matches Lisp's print behavior, which
    # never has a leading space). Python's token-concatenation pipeline can
    # accidentally introduce one when a leading constituent collapses to "".
    result = result.strip()
    result = capitalize_i(result)
    if capitalize_front:
        result = capitalize_first(result)
    if add_punct:
        result = result + punct

    return result
