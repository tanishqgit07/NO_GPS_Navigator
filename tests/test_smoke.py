import subprocess
import sys

import abraxas
from abraxas.cli import main


def test_set01_version_import():
    assert abraxas.__version__ == "0.1.0"


def test_set02_cli_version(capsys):
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == "0.1.0"
    out = subprocess.run([sys.executable, "-m", "abraxas", "version"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "0.1.0"


def test_set04_cli_help_returns_zero(capsys):
    assert main([]) == 0
