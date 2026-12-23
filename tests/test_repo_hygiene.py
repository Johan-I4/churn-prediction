"""Higiene del repositorio: credenciales, versiones, enlaces y type hints."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _lines(name: str) -> list[str]:
    return [ln.strip() for ln in (ROOT / name).read_text(encoding="utf-8").splitlines()]


def test_env_files_are_git_ignored():
    assert ".env" in _lines(".gitignore")


def test_env_files_are_not_sent_to_docker():
    assert ".env" in _lines(".dockerignore")


def test_env_example_has_no_real_key():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY=" in text
    for line in text.splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            assert line.split("=", 1)[1].strip() in ("", "tu_clave_aqui")


def test_no_secret_like_strings_in_source():
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "prompts").glob("*.md")):
        assert "sk-ant-" not in path.read_text(encoding="utf-8"), path


@pytest.mark.parametrize("name", ["requirements.txt", "requirements-dev.txt", "requirements-llm.txt"])
def test_dependencies_are_pinned_to_exact_versions(name):
    packages = [ln for ln in _lines(name) if ln and not ln.startswith(("#", "-r"))]
    assert packages and all("==" in ln for ln in packages)


def test_docker_uses_a_python_version_tested_in_ci():
    docker = re.search(r"^FROM python:(\d+\.\d+)", (ROOT / "Dockerfile").read_text(encoding="utf-8"), re.M)
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert docker and f'"{docker.group(1)}"' in workflow


def _functions(path: Path) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def test_every_function_in_src_has_type_hints():
    missing = [
        f"{path.name}:{f.lineno} {f.name}"
        for path in (ROOT / "src").rglob("*.py")
        for f in _functions(path)
        if f.returns is None
        or any(a.annotation is None for a in f.args.args + f.args.kwonlyargs if a.arg != "self" and a.arg != "cls")
    ]
    assert not missing, missing


@pytest.mark.parametrize("name", ["README.md", "reports/results.md", "reports/tuning.md", "powerbi/README.md", "sql/README.md"])
def test_relative_links_and_images_exist(name):
    """GitHub resuelve los enlaces desde la carpeta del archivo, no desde la raíz."""
    path = ROOT / name
    targets = re.findall(r"\]\(([^)#\s]+)", path.read_text(encoding="utf-8"))
    broken = [t for t in targets if "://" not in t and not (path.parent / t).exists()]
    assert not broken, broken
