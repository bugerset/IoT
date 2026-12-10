# Colab 묶음 스크립트(scripts/pack_colab.sh)와 노트북 파일 테스트.
#
# 실행: pytest tests/test_colab.py
import ast
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "finetune_colab.ipynb"


# 임시 git 저장소를 만들어 스크립트를 돌린다. 압축을 푼 폴더에서 check_dataset 까지 되는지 본다.
def test_pack_script_bundles_what_the_notebook_needs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    ignore = shutil.ignore_patterns("__pycache__")
    for name in ("llm", "tools", "dataset/llm"):
        shutil.copytree(ROOT / name, repo / name, ignore=ignore)
    (repo / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "pack_colab.sh", repo / "scripts")
    for name in ("requirements.txt", "pyproject.toml", "README.md"):
        shutil.copy(ROOT / name, repo / name)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_x.py").write_text("", "utf-8")

    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "t"]):
        subprocess.run([*git, *args], cwd=repo, check=True)
    # 커밋 안 한 파일은 zip 에 안 들어가야 함
    (repo / "llm" / "uncommitted.py").write_text("", "utf-8")

    result = subprocess.run(
        [str(repo / "scripts" / "pack_colab.sh")],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "커밋하지 않은 변경" in result.stdout

    with zipfile.ZipFile(repo / "colab_bundle.zip") as bundle:
        names = set(bundle.namelist())
        bundle.extractall(tmp_path / "unzipped")
    assert {
        "llm/__init__.py",
        "llm/finetune.py",
        "llm/fc_eval.py",
        "llm/check_dataset.py",
        "tools/__init__.py",
        "tools/check_policy.py",
        "tools/schema.json",
        "tools/scene_schema.json",
        "tools/alarm_policy.json",
        "dataset/llm/train.jsonl",
        "dataset/llm/eval_set.jsonl",
        "requirements.txt",
        "pyproject.toml",
    } <= names
    allowed = ("llm/", "tools/", "dataset/", "requirements.txt", "pyproject.toml")
    assert all(name.startswith(allowed) for name in names)
    assert "llm/uncommitted.py" not in names

    checked = subprocess.run(
        [sys.executable, "-m", "llm.check_dataset"],
        cwd=tmp_path / "unzipped",
        check=False,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0


# 노트북은 실행하지 않고 형식과 문법만 확인 (! % 줄은 파이썬이 아니라 뺌)
def test_notebook_is_nbformat4_with_parsable_code_and_no_outputs() -> None:
    notebook = json.loads(NOTEBOOK.read_text("utf-8"))
    assert notebook["nbformat"] == 4
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code_cells
    for cell in code_cells:
        source = "".join(cell["source"])
        python = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        ast.parse(python)
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
