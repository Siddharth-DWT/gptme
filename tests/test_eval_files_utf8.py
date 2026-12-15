"""Eval files cross the host boundary as UTF-8, not the host's locale.

The agent and the checks run in a UTF-8 world (a Linux container, or Python
writing UTF-8), but a Windows host defaulted to cp1252. That codec decodes
almost any bytes, so UTF-8 output came back garbled and binary artifacts came
back as text instead of base64; a task file with text outside the code page
could not be uploaded at all.
"""

import base64
import builtins
import importlib
from pathlib import Path

import pytest

from gptme.eval import execenv, filestore
from gptme.eval.execenv import DockerExecutionEnv, DockerGPTMeEnv
from gptme.eval.filestore import FileStore

# `gptme.eval.main` the attribute is the click command; this is the module.
eval_main = importlib.import_module("gptme.eval.main")

TEXT = "你好 café 🚀\n"
BINARY = b"\x89PNG\r\n\x1a\n\x00\xff\xfe"


@pytest.fixture(autouse=True)
def locale_io(monkeypatch):
    """Fail text I/O that leaves the encoding to the locale.

    On a UTF-8 host such I/O happens to work, so without this guard the tests
    would pass without the fix everywhere but Windows.
    """
    real_read_text = Path.read_text

    def text_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs:
            if "w" in mode or "a" in mode:
                raise UnicodeEncodeError("cp1252", str(file), 0, 1, "locale")
            raise UnicodeDecodeError("cp1252", b"\x81", 0, 1, "locale")
        return builtins.open(file, mode, *args, **kwargs)

    def read_text(self, *args, **kwargs):
        if "encoding" not in kwargs:
            raise UnicodeDecodeError("cp1252", b"\x81", 0, 1, "locale")
        return real_read_text(self, *args, **kwargs)

    for module in (execenv, filestore, eval_main):
        monkeypatch.setattr(module, "open", text_open, raising=False)
    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.fixture(params=["filestore", "docker"])
def env(request, tmp_path: Path):
    if request.param == "filestore":
        return FileStore(working_dir=tmp_path)
    return DockerExecutionEnv(host_dir=tmp_path)


def _root(env) -> Path:
    return env.working_dir if isinstance(env, FileStore) else env.host_dir


def test_upload_writes_utf8(env):
    env.upload({"note.txt": TEXT})

    assert (_root(env) / "note.txt").read_bytes() == TEXT.encode()


def test_download_reads_utf8_text_and_keeps_binary_as_base64(env):
    (_root(env) / "note.txt").write_bytes(TEXT.encode())
    (_root(env) / "image.png").write_bytes(BINARY)

    files = env.download()

    assert files["note.txt"] == TEXT
    assert files["image.png"] == base64.b64encode(BINARY)


def test_gptme_logs_are_read_as_utf8(tmp_path: Path):
    env = DockerGPTMeEnv(host_dir=tmp_path, log_dir=tmp_path / "logs")
    log = '{"role": "assistant", "content": "你好 café"}\n'
    (tmp_path / "logs" / "conversation.jsonl").write_bytes(log.encode())

    assert env.get_logs() == {"conversation.jsonl": log}


def test_write_results_round_trips_non_ascii_output(tmp_path: Path, monkeypatch):
    # The saved gen/run streams are the model's and the command's output. In
    # the locale, a Windows host cannot write "你好" and the save fails after
    # the whole run has finished.
    from gptme.eval.main import read_results_from_csv, write_results
    from gptme.eval.types import CaseResult, EvalResult, ModelConfig

    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path / "results"))
    config = ModelConfig(model="test-model", tool_format="tool")
    result = EvalResult(
        name="hello",
        status="success",
        results=[CaseResult(name="ok", passed=True, duration=0.1)],
        timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
        gen_stdout=TEXT,
        gen_stderr="",
        run_stdout="résultat ✅\n",
        run_stderr="",
        log_dir=tmp_path / "logs",
        workspace_dir=tmp_path / "工作区",
    )

    write_results({config: [result]})

    [csv_file] = (tmp_path / "results").rglob("eval_results.csv")
    [restored] = read_results_from_csv(str(csv_file))[config]
    assert restored.gen_stdout == TEXT
    assert restored.run_stdout == "résultat ✅\n"
    assert restored.workspace_dir == tmp_path / "工作区"
