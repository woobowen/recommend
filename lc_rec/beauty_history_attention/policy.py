"""Names and output boundaries shared by the formal and bounded entry points."""

from pathlib import Path


FORMAL_LABELS = {"bidirectional": "b", "causal": "a-prime"}


def formal_label(mode):
    try:
        return FORMAL_LABELS[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported formal mode: {mode}") from exc


def require_preflight_destination(output):
    path = Path(output)
    for candidate in (path.absolute(), path.resolve()):
        if any(part.startswith(f"formal-{label}-") for part in candidate.parts for label in FORMAL_LABELS.values()):
            raise ValueError("bounded preflight cannot write a formal B or A′ output")
