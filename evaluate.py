"""Fixed fictional scenarios, run at the transcript boundary."""
from demo import respond

CASES = [
    ("When am I free?", "9:16 a.m."),
    ("Show my calendar", "9:16 a.m."),
    ("Am I free next month?", "Try asking"),
    ("I spent one hundred twenty on lunch.", "Preview only: 120 "),
    ("Record 120 for lunch", "Preview only: 120 "),
    ("I might spend 120 on lunch", "No expense proposed."),
    ("I never paid 120 for lunch", "No expense proposed."),
    ("Did I spend 120 on lunch?", "No expense proposed."),
    ("I spent 120 and I spent 300", "No expense proposed."),
    ("I paid two thousand dollars", "No expense proposed."),
]


def run():
    failures = []
    for text, expected in CASES:
        actual = respond(text)
        ok = expected in actual
        print("PASS" if ok else "FAIL", text, "→", actual)
        if not ok:
            failures.append(text)
    if failures:
        raise SystemExit(f"{len(failures)} mismatches")


if __name__ == "__main__":
    run()
