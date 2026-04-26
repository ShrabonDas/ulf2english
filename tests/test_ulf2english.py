"""Tests for ulf2english.

Test cases are derived from the Lisp test suite in repos/ulf2english/test/.
Where the Lisp tests normalise punctuation/case before comparing, we do the
same: strip punctuation, lowercase, collapse whitespace.
"""
import re
import pytest
from ulf2english import ulf2english


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def strclean(s: str) -> str:
    """Lower-case, remove punctuation, collapse whitespace — mirrors Lisp strclean."""
    s = s.lower()
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def check(ulf, expected_raw: str) -> None:
    result = ulf2english(ulf)
    assert strclean(result) == strclean(expected_raw), (
        f"got {result!r}, expected {expected_raw!r}"
    )


def check_exact(ulf, expected: str) -> None:
    result = ulf2english(ulf)
    assert result == expected, f"got {result!r}, expected {expected!r}"


# ---------------------------------------------------------------------------
# Basic tense / number agreement  (bugfixes.lisp → no-type-error-on-number)
# ---------------------------------------------------------------------------

def test_number_in_quote():
    ulf = (('sub', 'how.pq',
            (('pres', 'do.aux-s'), 'you.pro',
             (('say.v', ('"', 2, '"')), ('adv-a', ('in.p', '|Latin|')), '*h'))),
           '?')
    check_exact(ulf, 'How do you say 2 in Latin?')


# ---------------------------------------------------------------------------
# Counterfactuals / conditionals  (examples-from-guidelines.lisp)
# ---------------------------------------------------------------------------

def test_cf_be_rich():
    check(
        ('I.pro', (('pres', 'wish.v'), ('tht', ('I.pro', (('cf', 'be.v'), 'rich.a'))))),
        "I wish I was rich",
    )


def test_cf_were_rich():
    check(
        ('I.pro', (('pres', 'wish.v'), ('tht', ('I.pro', (('cf', 'were.v'), 'rich.a'))))),
        "I wish I were rich",
    )


def test_cf_believe():
    check(
        ('I.pro', (('pres', 'wish.v'), ('tht', ('I.pro', (('cf', 'believe.v'), 'you.pro'))))),
        "I wish I believed you",
    )


def test_cf_be_destined():
    check(
        ((('cf', 'be-destined.aux-v'), 'he.pro', 'leave.v'),
         (('the.d', 'project.n'), (('cf', 'will.aux-s'), 'collapse.v'))),
        "Were he to leave the project would collapse",
    )


def test_cf_perf_been_rich():
    check(
        (('If.ps', ('I.pro', (('cf', 'perf'), ('be.v', 'rich.a')))),
         ('I.pro', (('pres', 'would.aux-s'), ('own.v', ('a.d', 'boat.n'))))),
        "If I had been rich I would own a boat",
    )


# ---------------------------------------------------------------------------
# Pluralisation  (examples-from-guidelines.lisp)
# ---------------------------------------------------------------------------

def test_all_cats_have_tails():
    check(
        (('all.d', ('plur', 'cat.n')), (('pres', 'have.v'), ('k', ('plur', 'tail.n')))),
        "All cats have tails",
    )


# ---------------------------------------------------------------------------
# Progressive / perfect
# ---------------------------------------------------------------------------

def test_progressive():
    check(('she.pro', (('pres', 'prog'), 'run.v')), "She is running")


def test_perfect_past():
    check(('he.pro', (('past', 'perf'), 'eat.v')), "He had eaten")


# ---------------------------------------------------------------------------
# Passive
# ---------------------------------------------------------------------------

def test_passive_basic():
    check(
        (('the.d', 'cake.n'),
         (('past', ('pasv', 'eat.v')), ('by.p-arg', ('the.d', 'cat.n')))),
        "The cake was eaten by the cat",
    )


# ---------------------------------------------------------------------------
# Inverted questions (yes/no and wh)
# ---------------------------------------------------------------------------

def test_yes_no_question_do():
    check_exact(
        ((('pres', 'do.aux-s'), 'you.pro', ('say.v', ('"', 2, '"'))), '?'),
        'Do you say 2?',
    )


def test_inverted_wh_you_person2():
    # 'you.pro' should trigger person=2 → "do" not "does"
    check(
        (('sub', 'who.pq',
          (('pres', 'do.aux-s'), 'you.pro', ('know.v', '*h'))),
         '?'),
        "Who do you know",
    )


# ---------------------------------------------------------------------------
# Participles  (bugfixes.lisp → participles-from-doc)
# ---------------------------------------------------------------------------

def test_mod_n_participle():
    check(
        ('I.pro', (('past', 'greet.v'),
                   ('the.d', (('mod-n', ('frequently.adv-f', 'return.v')),
                               ('member-of.n', '*ref'))))),
        "I greeted the frequently returning member",
    )


def test_mod_n_passive_participle():
    check(
        ('we.pro', (('pres', ('pasv', 'require.v')),
                    ('to', ('submit.v',
                             ('a.d', (('mod-n', ('carefully.adv-a', ('pasv', 'write.v'))),
                                      'notice.n')))))),
        "We are required to submit a carefully written notice",
    )


def test_adv_a_participle():
    check(
        ('I.pro', (('past', 'go.v'), 'back.adv-a',
                   ('to.p-arg', ('k', 'sleep.n')),
                   ('adv-a', ('perf', ('hear.v', 'this.pro', 'before.adv-e'))))),
        "I went back to sleep having heard this before",
    )


# ---------------------------------------------------------------------------
# Vocatives  (bugfixes.lisp → vocatives-from-doc)
# ---------------------------------------------------------------------------

def test_vocative_before():
    check(
        (('voc', '|Mary|'), ('I.pro', (('pres', 'see.v'), 'you.pro'))),
        "Mary I see you",
    )


# ---------------------------------------------------------------------------
# Imperatives  (examples-from-guidelines.lisp)
# ---------------------------------------------------------------------------

def test_imperative_go_home():
    check(
        (('{you}.pro', (('pres', 'go.v'), ('k', 'home.n'))), '!'),
        "Go home",
    )


# ---------------------------------------------------------------------------
# Possessives
# ---------------------------------------------------------------------------

def test_proper_possessive():
    result = ulf2english(('|John|\'s.d', 'book.n'))
    assert strclean(result) == strclean("John's book")


# ---------------------------------------------------------------------------
# Quotes
# ---------------------------------------------------------------------------

def test_quote_number():
    result = ulf2english(('say.v', ('"', 2, '"')))
    assert '2' in result


# ---------------------------------------------------------------------------
# Simple past / first person
# ---------------------------------------------------------------------------

def test_simple_past_run():
    check_exact(('I.pro', (('past', 'run.v'),)), 'I ran.')
