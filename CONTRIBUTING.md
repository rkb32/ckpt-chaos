# Contributing

Setup:

    pip install -e .
    pip install torch --index-url https://download.pytorch.org/whl/cpu

Tests:

    python -m unittest discover tests -v

Rules:

- A change to `invariants.py` needs a test in `tests/test_invariants.py`.
- A new target needs a `TARGETS` entry in `runner.py`, a `NEWEST` function if its layout is not `checkpoint-N/`, and a bench test.
- Matrix rows: one run folder per row, at least 5 controls, and paste the `ckpt-chaos scoreboard` output.
- Do not put personal contact information in issues. Use GitHub.
