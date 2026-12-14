"""An agent's gptme.toml is written and read as UTF-8, not the machine locale.

`get_project_config()` decodes gptme.toml as UTF-8 (TOML is defined to be
UTF-8), so a writer that uses the locale breaks the round trip on Windows: a
cp1252 install writes "Café" as a byte that is not valid UTF-8, and a name
outside the code page ("助手") cannot be written at all.
"""

import builtins
import locale
from pathlib import Path

import pytest
import tomlkit

from gptme.agent import doctor, workspace
from gptme.agent.doctor import DoctorReport, check_gptme_toml, check_lessons
from gptme.agent.workspace import _merge_project_config, write_agent_config
from gptme.config.project import get_project_config

NAME = "Café 助手"


@pytest.fixture
def locale_io(monkeypatch):
    """Fail text I/O that leaves the encoding to the locale.

    On a UTF-8 host such I/O happens to work, so without this guard the tests
    would pass without the fix everywhere but Windows.
    """
    real_read_text, real_write_text = Path.read_text, Path.write_text

    def read_text(self, *args, **kwargs):
        if "encoding" not in kwargs:
            raise UnicodeDecodeError("cp1252", b"\x81", 0, 1, "simulated locale")
        return real_read_text(self, *args, **kwargs)

    def write_text(self, data, *args, **kwargs):
        if "encoding" not in kwargs:
            raise UnicodeEncodeError("cp1252", data, 0, 1, "simulated locale")
        return real_write_text(self, data, *args, **kwargs)

    def text_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs:
            raise UnicodeEncodeError("cp1252", str(file), 0, 1, "simulated locale")
        return builtins.open(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "write_text", write_text)
    for module in (workspace, doctor):
        monkeypatch.setattr(module, "open", text_open, raising=False)


def _agent_name(path: Path) -> str:
    text = (path / "gptme.toml").read_bytes().decode("utf-8")
    return tomlkit.parse(text)["agent"]["name"]


@pytest.mark.usefixtures("locale_io")
def test_write_agent_config_writes_utf8(tmp_path: Path):
    write_agent_config(tmp_path, NAME)

    assert _agent_name(tmp_path) == NAME
    config = get_project_config(tmp_path)
    assert config is not None
    assert config.agent is not None
    assert config.agent.name == NAME


@pytest.mark.usefixtures("locale_io")
def test_merge_without_a_config_writes_utf8(tmp_path: Path):
    _merge_project_config(tmp_path, NAME, None)

    assert _agent_name(tmp_path) == NAME


@pytest.mark.usefixtures("locale_io")
def test_merge_in_place_keeps_non_ascii_text(tmp_path: Path):
    # The in-place edit reads the template and writes it back.
    (tmp_path / "gptme.toml").write_bytes(
        '[prompt]\nfiles = ["README.md"]  # résumé\n'.encode()
    )

    _merge_project_config(tmp_path, NAME, None)

    text = (tmp_path / "gptme.toml").read_bytes().decode("utf-8")
    assert "# résumé" in text
    assert _agent_name(tmp_path) == NAME


def test_merge_in_place_reencodes_a_legacy_config_and_keeps_the_original(
    tmp_path: Path, monkeypatch
):
    # A gptme.toml an older gptme wrote in the cp1252 locale still loads, and
    # its original bytes are kept before it is rewritten as UTF-8.
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252", raising=False)
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "cp1252")
    legacy = '[prompt]\nfiles = ["README.md"]  # caf\xe9\n'.encode("cp1252")
    (tmp_path / "gptme.toml").write_bytes(legacy)

    _merge_project_config(tmp_path, "Agent", None)

    text = (tmp_path / "gptme.toml").read_bytes().decode("utf-8")
    assert "# café" in text
    assert (tmp_path / "gptme.toml.orig").read_bytes() == legacy


@pytest.mark.usefixtures("locale_io")
def test_doctor_reads_gptme_toml_as_utf8(tmp_path: Path):
    (tmp_path / "gptme.toml").write_bytes(
        f'[agent]\nname = "{NAME}"\n\n[lessons]\ndirs = ["leçons"]\n'.encode()
    )
    (tmp_path / "leçons").mkdir()

    report = DoctorReport()
    check_gptme_toml(tmp_path, report)
    check_lessons(tmp_path, report)

    messages = {r.name: r.message for r in report.results}
    assert messages["Agent name"] == f"configured: {NAME}"
    # check_lessons falls back to the default dirs if it cannot read the file.
    assert messages["Lessons"] != "no lesson directories found"
