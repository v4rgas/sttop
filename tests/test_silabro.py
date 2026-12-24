import pytest

from sttop import stt
from sttop.config import SttConfig


@pytest.fixture
def install(tmp_path, monkeypatch):
    """Put a stand-in `silabro` with the given shell body on PATH."""

    def write(body: str) -> None:
        script = tmp_path / "silabro"
        script.write_text(f"#!/bin/sh\n{body}\n")
        script.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")

    return write


def test_utterance_goes_through_silabro(install):
    install('[ "$1" = --transcribe ] || exit 9; n=$(wc -c); echo "bytes: $((n))"')
    transcriber = stt.build(SttConfig(backend="silabro", language="es"))
    result = transcriber.transcribe(b"\x00\x01" * 8000)
    assert result.text == "bytes: 16000"
    assert result.language == "es"


def test_setup_problem_stops_the_session_with_silabros_message(install):
    install('echo "No Groq API key." >&2; exit 1')
    with pytest.raises(RuntimeError, match="No Groq API key"):
        stt.build(SttConfig(backend="silabro"))


def test_finds_the_installed_app_when_path_lacks_it(install, monkeypatch, tmp_path):
    install("cat >/dev/null; echo hola")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr("sttop.stt.silabro.INSTALLED", tmp_path / "silabro")
    transcriber = stt.build(SttConfig(backend="silabro"))
    assert transcriber.transcribe(b"\0\0").text == "hola"


def test_missing_silabro_says_how_to_get_it(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("sttop.stt.silabro.INSTALLED", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="github.com/v4rgas/silabro"):
        stt.build(SttConfig(backend="silabro"))
