"""Cloud transcription through Silabro, the dictation app.

Silabro owns the Groq key, language, formatting prompt, output rules and cost
tracking. sttop only hands it one utterance at a time on standard input.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

from ..config import SttConfig
from .base import Transcript

MAC_APP = Path.home() / "Applications/Silabro.app/Contents/MacOS/Silabro"

#: Covers Silabro's own limits for its two requests (45 s each on macOS).
TIMEOUT_S = 100


def _executable() -> str:
    found = shutil.which("silabro")
    if found is None and platform.system() == "Darwin" and MAC_APP.exists():
        found = str(MAC_APP)
    if found is None:
        raise RuntimeError("Silabro is not installed: https://github.com/v4rgas/silabro")
    return found


class SilabroTranscriber:
    describe = "silabro/groq cloud"

    def __init__(self, config: SttConfig) -> None:
        self.config = config
        self._command = [_executable(), "--transcribe"]
        # Empty input makes Silabro check its setup without calling Groq, so a
        # missing key stops the session here and not at the first utterance.
        self.transcribe(b"")

    def transcribe(self, pcm: bytes) -> Transcript:
        result = subprocess.run(
            self._command, input=pcm, capture_output=True, timeout=TIMEOUT_S
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.decode(errors="replace").strip())
        return Transcript(
            text=result.stdout.decode().strip(), language=self.config.language
        )

    def close(self) -> None:
        """Nothing stays open between utterances."""
