#!/bin/bash
set -e

cd "$(dirname "$0")"
source .venv/bin/activate

# --- Help ---
show_help() {
    cat << 'EOF'
Usage: ./run_tests.sh [OPTIONS] [PYTEST_ARGS...]

Run the test suite for simple-llm.

Options:
  -h, --help          Show this help message
  -v, --verbose       Verbose output (pytest -v)
  -q, --quiet         Quiet output (pytest -q)
  -s, --stats         Show detailed test stats (durations, slowest tests)
  --coverage          Run with coverage report
  --unit              Run unit tests only (exclude interactive tests)
  --interactive       Run interactive tests only
  --file FILE         Run tests from a specific file
  --quick             Run fast tests only (skip slow ones)
  -k EXPR             Run tests matching expression (passed to pytest -k)

Examples:
  ./run_tests.sh                          # Run all tests with stats
  ./run_tests.sh -v                       # Verbose output
  ./run_tests.sh --unit                   # Unit tests only
  ./run_tests.sh --interactive            # Interactive runner tests only
  ./run_tests.sh --file tests/test_model.py  # Single file
  ./run_tests.sh -k "attention"           # Tests matching "attention"
  ./run_tests.sh --coverage               # With coverage report
  ./run_tests.sh --quick                  # Skip slow tests
EOF
}

# --- Parse arguments ---
PYTEST_ARGS=()
VERBOSE=""
STATS="1"
COVERAGE=""
TARGET_DIR="tests/"
EXTRA_K=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) show_help; exit 0 ;;
        -v|--verbose) PYTEST_ARGS+=("-v"); shift ;;
        -q|--quiet) PYTEST_ARGS+=("-q"); STATS=""; shift ;;
        -s|--stats) STATS="1"; shift ;;
        --coverage) COVERAGE="1"; shift ;;
        --unit)
            TARGET_DIR="tests/ --ignore=tests/test_interactive.py"
            shift ;;
        --interactive)
            TARGET_DIR="tests/test_interactive.py"
            shift ;;
        --file)
            TARGET_DIR="$2"; shift 2 ;;
        --quick)
            PYTEST_ARGS+=("-m" "not slow")
            shift ;;
        -k)
            EXTRA_K="$2"; shift 2 ;;
        *)
            PYTEST_ARGS+=("$1"); shift ;;
    esac
done

# Add expression filter if provided
if [ -n "$EXTRA_K" ]; then
    PYTEST_ARGS+=("-k" "$EXTRA_K")
fi

# --- Check pytest is installed ---
if ! python -m pytest --version &>/dev/null; then
    echo "Installing pytest..."
    pip install pytest pytest-cov -q
fi

# --- Build command ---
echo ""
echo "==========================================="
echo "  SIMPLE-LLM Test Suite"
echo "==========================================="
echo ""

CMD="python -m pytest $TARGET_DIR"

# Default: show stats (durations of slowest tests)
if [ -n "$STATS" ]; then
    PYTEST_ARGS+=("--tb=short" "--durations=10" "--durations-min=0.1")
fi

# Coverage
if [ -n "$COVERAGE" ]; then
    if ! python -m pytest_cov --version &>/dev/null 2>&1; then
        pip install pytest-cov -q
    fi
    PYTEST_ARGS+=("--cov=src" "--cov=configs" "--cov-report=term-missing")
fi

# Add -v by default if not quiet
if [[ ! " ${PYTEST_ARGS[*]} " =~ " -q " ]] && [[ ! " ${PYTEST_ARGS[*]} " =~ " -v " ]]; then
    PYTEST_ARGS+=("-v")
fi

echo "Running: python -m pytest $TARGET_DIR ${PYTEST_ARGS[*]}"
echo ""

# --- Run tests ---
python -m pytest $TARGET_DIR "${PYTEST_ARGS[@]}"
EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "==========================================="
    echo "  All tests passed!"
    echo "==========================================="
else
    echo "==========================================="
    echo "  Some tests failed (exit code: $EXIT_CODE)"
    echo "==========================================="
fi

exit $EXIT_CODE
