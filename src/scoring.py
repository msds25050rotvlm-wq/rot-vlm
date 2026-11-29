"""Strict answer scoring used for every reported number (see bin/18_strict_rescoring.py for the audit)."""
from src.rot import strict_letter  # noqa: F401  (single definition, shared with the RoT code)


def is_correct(run, gold):
    """A run counts as correct only if it finished within the cap AND its strictly parsed letter equals the gold."""
    return bool(run.get("finished", True)) and strict_letter(run.get("answer", "")) == gold


def score(answer, gold):
    """Letter-only check (used by the early baseline script, which also stores `finished`)."""
    return strict_letter(answer) == gold
