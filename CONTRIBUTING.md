# Contributing

Questions, bug reports, and ideas are welcome as [issues](https://github.com/RedaElMakroum/household-heating-flexibility/issues). For a bug, please add a short script that shows it and the versions of Python and the package.

## Changing the code

```bash
git clone https://github.com/RedaElMakroum/household-heating-flexibility.git
cd household-heating-flexibility
pip install -e ".[test]" ruff
pytest
ruff check .
```

Then open a pull request that says what changes and why. For a larger change, please open an issue first.

- New behavior needs a test.
- `tests/test_reference.py` compares the ready-made scenarios `S1` and `S3` with stored results. If a change moves them on purpose, say so in the pull request and explain the difference.
- Add a line to `CHANGELOG.md`.
- Please do not add data that others may not share, such as time-use survey microdata.
