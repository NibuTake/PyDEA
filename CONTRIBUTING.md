# Contribution Guidelines
We appreciate any efforts that help us to make this module better!
You can help with code, reporting error or adding document.

There are some ways to sophisticate this project:
- Implement a feature
    - If you have some functions or idea about DEA, please open an issue first to discuss.
- Complement document
    - Unfortunately, the tutorial is not yet sufficient. It would be helpful if you could add the missing information.
- Refactor code
    - If you find a better implementation than the existing code, please let us know.
- Report a bug
    - If you find a bug, please report it. It is an opportunity to strengthen the reliability of the module.
- Add an advanced application
    - The idea of applying DEA is to increase creativity for the user. If you come up with one, please open an issue.


## Where to start

| Question | Check first |
| --- | --- |
| Which models can I import? | [Public exports](src/Pyfrontier/frontier_model/__init__.py) and the exported object's signature. |
| Which scale options does a model accept? | [FrontierType](src/Pyfrontier/domain/type.py) for shared options. Check the individual signature for extensions and restrictions. |
| How is a score computed? | Start in [frontier_model](src/Pyfrontier/frontier_model/). Follow solver calls into [solver](src/Pyfrontier/solver/) when present. FDH compares observations directly. |
| Which LP solver runs? | [solve](src/Pyfrontier/solver/_lp.py) picks it once per process. The same file holds every difference between PuLP 3 and 4, so create variables and read statuses through it. |
| Where is the expected behavior tested? | [Model tests](tests/frontier_model/) for numerical behavior and [typing_calls.py](tests/typing_calls.py) for selected public call signatures. |
| Which Python versions and commands run in CI? | [Test workflow](.github/workflows/unit_test.yml) and [project configuration](pyproject.toml). [Latest dependencies](.github/workflows/latest_dependencies.yml) tests without `uv.lock`. |
| Where do I edit a tutorial? | [Tutorial sources](tutorials/src/). The build generates copies in `tutorials/build/` and `_docs_src/tutorials/`. |

For changes to a result class, use the standard-library lookup tool to see
the class, methods with the same name and test paths in one pass.

```sh
python tools/lookup.py WindowResult reference_weights --tests window_analysis
```

Use exact Python names. Without `--tests`, the tool looks for the listed
symbols in test expressions. It parses source without importing the package.
It cannot resolve aliases or distinguish unrelated uses of the same name.

To check the stored fields before reading a long result class, use
`python tools/lookup.py NetworkSavings --fields-only`. This lists direct
annotated names and keeps test paths. It omits inherited fields and class
docstrings. Name a method explicitly to include its body or drop the flag
to read the full definition.

To include the shared weight filter and a model test in the same read, try

```sh
python tools/lookup.py DirectionalResult reference_weights active_weights --tests DirectionalDEA --show-test
```

Among files that reference the model, `--show-test` includes the source
only when exactly one filename after `test_` matches the start of the
model name (ignoring case and underscores). Check the listed paths if
the match is missing or ambiguous.

Peer test: weights [0, 0.25, 0.75], threshold 0.25 gives {2: 0.75}.

When you know a public symbol, find its definition and related tests
together. From the repository root, try the following command.

```sh
git grep -l -w fdh_paths -- 'src/Pyfrontier/frontier_model/*.py' 'tests/frontier_model/*.py'
```

Check the definition and a test that calls it directly. Matches can also
be re-exports or docstrings. If a name is aliased, follow the public
export and search for the local name or expand the search to the full tree.

Each Python block in the [README](README.md) should run on its own
against the checkout. Run `uv run pytest -q tests/test_readme.py` to
locate broken examples by README line. This checks execution only.
Keep numerical assertions in the corresponding model tests.

## Issue Guidelines
Preparing...

## Pull Request Guidelines
If you make a pull request, please follow the guidelines below:

- [Setup](#setup)
- [Lint, format and check types](#lint-format-and-check-types)
- [Tests](#unit-tests)
- [Documentation](#documentation)
- [Creating a Pull Request](#pull-request)

### Setup

#### Prerequisites

- Python 3.8 or higher
- [uv](https://github.com/astral-sh/uv) (recommended package manager)

#### Setup Development Environment

1. Fork the repository
2. Clone your fork and navigate to the directory
3. Install dependencies:

```bash
# Install dependencies
uv sync --all-groups
```

### Lint, format and check types

Ruff and ty cover all Python modules under `src/` and `tests/`. CI runs
these checks on Python 3.12. For a local change, pass the affected paths
to each command to get file and line diagnostics first. Run the full
checks before opening a pull request.

```bash
uv run --locked --group quality ruff check
uv run --locked --group quality ruff format --check
uv run --locked --group quality ty check --output-format concise
uv run --locked --group quality pre-commit install
```

Use `ruff check --fix` for safe fixes and `ruff format` to apply formatting.
Review the diff before committing. Source functions require annotations.
Tests are type-checked, with annotations optional for test functions and
fixtures. For intentional invalid inputs, restrict any necessary exception
to the expected diagnostic on that line. Run pytest as well. Numerical
results, reference sets and solver status need behavioral tests.

### Unit tests

#### Run tests with current Python version

```bash
uv run pytest tests/ --cov=src/Pyfrontier
```

#### Test across all Python versions (3.8-3.13)

```bash
bash test_all_versions.sh
```

#### Test specific Python version only

```bash
bash test_all_versions.sh 3.13
```

**Note**: The `test_all_versions.sh` script automatically downloads and tests against all supported Python versions (3.8-3.13) using uv. No manual Python installation required!

### Documentation

We use [Sphinx](https://www.sphinx-doc.org/en/master/index.html) to generate documentation.
Basically, it is generated from docstrings, and the tutorials are generated from Python files found in [tutorials/](./tutorials/).

#### Build documentation locally

```bash
bash build_docs.sh
```

This command generates the docs folder. Run this command if you have updated docstrings or if you have updated or added tutorials.

#### Documentation Deployment

Documentation is automatically deployed to GitHub Pages via GitHub Actions when:
- A new release is published
- Changes are pushed to `main` branch (docs-related files)
- Manually triggered via workflow dispatch

**First-time GitHub Pages Setup:**
1. Go to repository Settings → Pages
2. Under "Build and deployment":
   - Source: Select "GitHub Actions"
3. The workflow will automatically deploy on the next trigger

### Pull request
No policy has been set at this time.

### Deploy

```bash
rm -rf dist build src/Pyfrontier.egg-info
uv build
uv run twine upload --repository testpypi dist/*
```