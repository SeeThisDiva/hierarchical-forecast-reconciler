param(
    [ValidateSet("test", "profile", "reproduce", "lint", "typecheck", "stress", "app", "validate")]
    [string]$Task = "test"
)

$ErrorActionPreference = "Stop"
$Py = ".\.venv\Scripts\python.exe"
$Pytest = ".\.venv\Scripts\pytest.exe"
$Ruff = ".\.venv\Scripts\ruff.exe"
$Mypy = ".\.venv\Scripts\mypy.exe"
$Streamlit = ".\.venv\Scripts\streamlit.exe"

switch ($Task) {
    "test" { & $Pytest -v --cov=reconciler --cov-report=term-missing tests/ }
    "profile" { & $Py -m reconciler.cli profile }
    "reproduce" { & $Py -m reconciler.cli reproduce }
    "lint" { & $Ruff check src tests app scripts }
    "typecheck" { & $Mypy src }
    "stress" { & $Py scripts/stress_test.py }
    "app" { & $Streamlit run app/simulator.py }
    "validate" { & $Py -m reconciler.cli validate }
}
