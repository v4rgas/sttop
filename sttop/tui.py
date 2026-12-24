"""The terminal UI - a live transcript with level meters, in the `top` idiom."""

from __future__ import annotations

import asyncio
import contextlib
from enum import Enum
from pathlib import Path

from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.selection import Selection
from textual.strip import Strip
from textual.suggester import Suggester
from textual.widgets import Footer, Input, ProgressBar, RichLog, Static

from .config import Config
from .diarize import SELF_LABEL
from .engine import Engine, EngineStatus
from .journal import Utterance, clock, file_session, name_candidates
from .terminal import detect_theme
from .updates import UpdateNotice, start_update_check

SPEAKER_COLORS = ["cyan", "magenta", "yellow", "green", "blue", "red"]

#: Below this width the timestamp/speaker gutter costs more than it earns, and
#: an utterance is given its own header line instead.
NARROW = 46
#: Room a wrapped line needs to the right of the gutter before stacking beats
#: aligning - narrower than this and text arrives a word at a time.
MIN_TEXT = 24


def meter(level: float, width: int = 10) -> str:
    filled = int(max(0.0, min(1.0, level)) * width)
    return "█" * filled + "·" * (width - filled)


def shorten(path: Path | None, width: int) -> str:
    """Fit a session path into `width`, giving up directories before the name.

    The filename is how you find the session again; the directory is the same
    for every session you will ever record.
    """
    if path is None:
        return ""
    text = str(path)
    home = str(Path.home())
    if text.startswith(home + "/"):
        text = "~" + text[len(home) :]
    if len(text) <= width:
        return text
    name = path.name
    return name if len(name) >= width else f"…/{name}"


def _parse_rename(raw: str) -> tuple[str, str] | None:
    """Split an `old=new` rename entry, or None if it isn't one."""
    old, sep, new = raw.partition("=")
    if not sep:
        return None
    old, new = old.strip(), new.strip()
    return (old, new) if old and new else None


class StatusBar(Static):
    """Top line: clock, sources, backend, backlog.

    One line, always - so it sheds detail as the terminal narrows rather than
    letting the useful half scroll off the right edge. What survives longest is
    what you cannot get anywhere else on screen: that it is still recording,
    and for how long.
    """

    def render_status(self, status: EngineStatus) -> None:
        self.update(status_line(status, self.size.width or 80))


def status_line(status: EngineStatus, width: int) -> str:
    """The richest variant that fits, rather than a guess keyed on width.

    Guessing where the cutoffs fall is how a status bar ends up one column too
    long on somebody else's font and backend name; this measures instead.
    """
    if status.loading and not status.running:
        text = f"sttop  starting {clock(status.loading_elapsed)}"
        return str(Text(text[:width], style="yellow"))
    state = "[yellow]paused[/]" if status.paused else "[green]●[/] rec"
    if not status.running:
        state = "[dim]idle[/]"
    head = f"[b]sttop[/]  {state} [b]{clock(status.elapsed)}[/]"

    def meters(bars: int) -> str:
        mic = meter(status.levels.get("mic", 0.0), bars)
        system = meter(status.levels.get("system", 0.0), bars)
        return f"mic [cyan]{mic}[/]  sys [magenta]{system}[/]"

    backlog = (
        f"[red]queue {status.backlog}[/]"
        if status.backlog > 3
        else f"queue {status.backlog}"
    )
    counts = [backlog, f"{status.utterances} lines", f"{status.speakers} voices"]

    def joined(bars: int, tail: list[str]) -> str:
        parts = [head, meters(bars)]
        if tail:
            parts.append(f"[dim]{' · '.join(tail)}[/]")
        return "   ".join(parts)

    # Richest first. Detail goes before the meters, and the meters before the
    # clock: what you cannot learn anywhere else on screen survives longest.
    for candidate in (
        joined(10, [status.backend, status.diarizer, *counts]),
        joined(10, [status.diarizer, *counts]),
        joined(10, counts),
        joined(10, counts[:1]),
        joined(10, []),
        joined(4, []),
        head,
    ):
        if _visible(candidate) <= width:
            return candidate
    return head


def _visible(markup: str) -> int:
    """Width of `markup` once the tags are gone."""
    return len(Text.from_markup(markup))


class TranscriptLog(RichLog):
    """The scrolling transcript.

    Each utterance is a two-column grid rather than one padded string, so a
    line that wraps continues *under the text*, not back at the left margin
    where it reads as a new speaker's turn.

    Drag to select. RichLog has no text selection of its own, so this maps
    screen cells to log lines, paints the selection and extracts its text.
    """

    ALLOW_SELECT = True

    def __init__(self) -> None:
        super().__init__(wrap=True, markup=True, auto_scroll=True)
        self._colors: dict[str, str] = {}
        #: Widest label seen, so the gutter fits renamed speakers ("Ana",
        #: "Interviewer") instead of clipping them to spk-sized boxes.
        self._label_width = 4
        #: Whether the log followed new lines before a selection paused that.
        self._was_at_end = True

    def color_for(self, speaker: str) -> str:
        if speaker == SELF_LABEL:
            return "bold cyan"
        if speaker not in self._colors:
            index = len(self._colors) % len(SPEAKER_COLORS)
            self._colors[speaker] = SPEAKER_COLORS[index]
        return self._colors[speaker]

    @property
    def _width(self) -> int:
        return self.size.width or 80

    def add(self, utterance: Utterance) -> None:
        speaker = Text(utterance.speaker, style=self.color_for(utterance.speaker))
        stamp = Text(clock(utterance.start), style="dim")
        self._label_width = max(self._label_width, len(utterance.speaker))

        gutter = len(stamp) + self._label_width + 2
        if self._width < NARROW or self._width - gutter < MIN_TEXT:
            # No room for a gutter and a readable column of text both. Give the
            # utterance its own header line and let the text have the width.
            header = stamp.copy()
            header.append(" ")
            header.append(speaker)
            self.write(header)
            self.write(Text(utterance.text))
            return

        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(width=len(stamp), no_wrap=True)
        grid.add_column(width=self._label_width, no_wrap=True, overflow="ellipsis")
        grid.add_column(ratio=1, overflow="fold")
        grid.add_row(stamp, speaker, Text(utterance.text))
        self.write(grid)

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        scroll_x, scroll_y = self.scroll_offset
        line = scroll_y + y
        if line >= len(self.lines):
            return strip
        selection = self.text_selection
        span = selection.get_span(line) if selection else None
        if span is not None:
            start, end = span
            end = strip.cell_length if end == -1 else end
            style = self.screen.get_component_rich_style("screen--selection")
            if style.color == style.bgcolor:
                # How Textual resolves "keep the text's own color" themes.
                style = Style(bgcolor=style.bgcolor)
            selected = Segment.apply_style(strip.crop(start, end), post_style=style)
            strip = Strip.join([strip.crop(0, start), Strip(selected), strip.crop(end)])
        return strip.apply_offsets(scroll_x, line)

    def selection_updated(self, selection: Selection | None) -> None:
        # New lines must not scroll the text away from under the mouse.
        if selection is not None and self.auto_scroll:
            self._was_at_end = self.is_vertical_scroll_end
            self.auto_scroll = False
        elif selection is None and not self.auto_scroll:
            self.auto_scroll = True
            if self._was_at_end:
                self.scroll_end(animate=False)
        self.refresh()

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """The selected text, with each wrapped turn joined back into one line."""
        rows = selection.extract("\n".join(line.text for line in self.lines))
        turns: list[str] = []
        for row in rows.split("\n"):
            # Only the wrapped rows of a turn leave the timestamp column blank.
            if turns and row.startswith(" "):
                turns[-1] = f"{turns[-1]} {row.strip()}".rstrip()
            else:
                turns.append(row.strip())
        return "\n".join(turns), "\n"

    def note(self, message: str) -> None:
        """An aside from the app itself - warnings, merges, errors."""
        self.write(Text(message, style="dim"), shrink=True)


class NameSuggester(Suggester):
    """The phantom text: the first completion Tab would give."""

    def __init__(self, directory: Path) -> None:
        super().__init__(use_cache=False, case_sensitive=True)
        self.directory = directory

    async def get_suggestion(self, value: str) -> str | None:
        return next(iter(name_candidates(self.directory, value)), None)


class Leave(Enum):
    """What NameScreen can answer besides a name to save under."""

    DISCARD = "discard"


class NameScreen(ModalScreen[str | Leave | None]):
    """Asked on the way out: where to file the session, e.g. `micelio/daily`.

    Tab completes against existing folders and names; Tab again cycles the
    other matches for what was typed. Enter files it (empty keeps the dated
    default name), Escape goes back to recording, Ctrl+D throws the session away.
    """

    CSS = """
    NameScreen { align: center middle; }
    NameScreen > Vertical {
        width: 60; max-width: 100%; height: auto;
        padding: 0 1; border: round $accent; background: $panel;
    }
    NameScreen Input { display: block; dock: none; }
    NameScreen Static { color: $text-muted; }
    """

    BINDINGS = [
        Binding("tab", "complete", show=False, priority=True),
        Binding("escape", "cancel", show=False),
        # Priority: the text field binds ctrl+d to delete a character.
        Binding("ctrl+d", "discard", show=False, priority=True),
    ]

    def __init__(self, directory: Path) -> None:
        super().__init__()
        self.directory = directory
        self._cycle: list[str] = []
        self._at = 0

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("save session as")
            suggester = NameSuggester(self.directory)
            yield Input(placeholder="folder/name", suggester=suggester)
            yield Static("tab complete · enter save & quit · esc back")
            yield Static("ctrl+d quit without saving")

    def action_complete(self) -> None:
        field = self.query_one(Input)
        if self._cycle and field.value == self._cycle[self._at]:
            self._at = (self._at + 1) % len(self._cycle)
        else:
            self._cycle, self._at = name_candidates(self.directory, field.value), 0
            if not self._cycle:
                return
        field.value = self._cycle[self._at]
        field.cursor_position = len(field.value)

    def action_discard(self) -> None:
        self.dismiss(Leave.DISCARD)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()  # not the app's rename field
        self.dismiss(event.value.strip())


class SttopApp(App):
    CSS = """
    /* No scrollbars anywhere: everything wraps, so a horizontal bar would
       only ever be an artifact, and the vertical one costs a column that
       matters at 40 columns and buys nothing the wheel does not. */
    Screen { layout: vertical; overflow: hidden; }
    StatusBar { height: 1; padding: 0 1; background: $panel; color: $text; }
    #banner { height: auto; max-height: 2; padding: 0 1; color: $text-muted; }
    #loading-progress { height: 1; margin: 0 1; }
    TranscriptLog {
        height: 1fr;
        padding: 0 1;
        overflow-x: hidden;
        scrollbar-size-vertical: 0;
        scrollbar-size-horizontal: 0;
    }
    Input { display: none; dock: bottom; }
    Input.visible { display: block; }
    """

    BINDINGS = [
        Binding("q", "quit", "quit"),
        Binding("space", "pause", "pause"),
        Binding("r", "rename", "rename speaker"),
        Binding("y", "yank", "copy transcript"),
        Binding("ctrl+c", "finish", show=False),
    ]

    def __init__(
        self, config: Config, title: str | None = None, cipher=None
    ) -> None:
        super().__init__()
        self.config = config
        self.session_title = title
        self.engine = Engine(
            config, self._on_utterance, self._on_error, self._on_rename, cipher=cipher
        )
        self.journal_path: Path | None = None
        self._pull_worker = None
        self._finishing = False
        #: The user chose to delete this session on the way out.
        self.discarded = False
        self._pipeline_banner = False
        # Resolved before Textual grabs the terminal - the OSC 11 query needs
        # raw mode and a tty that nobody else is reading.
        self._theme = detect_theme(config.ui.theme)

    # -- composition -------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield StatusBar()
        yield Static("", id="banner")
        yield ProgressBar(total=None, show_eta=False, show_percentage=False,
                          id="loading-progress")
        yield TranscriptLog()
        yield Input(placeholder="rename: old=new  (e.g. spk1=Ana)", id="rename")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "sttop"
        self.theme = self._theme
        start_update_check(self._on_update_available)
        self._banner("loading model…")
        self.set_interval(0.2, self._refresh_status)
        # prepare() offloads the slow model load itself, so this stays on the loop.
        self.run_worker(self._boot(), exclusive=True)
        if self.config.storage.git_remote:
            # Other machines may have pushed sessions since last time; fetch
            # them while the model loads. Keep the asyncio task itself: waiting
            # on a Textual Worker from an action can deadlock the app's worker
            # manager during shutdown.
            self._pull_worker = asyncio.create_task(
                self._pull_remote(), name="pull-sessions"
            )

    async def _boot(self) -> None:
        try:
            self.journal_path = await self.engine.start(self.session_title)
        except Exception as exc:
            # A start that failed halfway still left the models loaded, the
            # executor thread running, the journal open and - if the mic came
            # up before the failure - an ffmpeg reading from it.
            with contextlib.suppress(Exception):
                await self.engine.stop()
            self._fatal(f"{type(exc).__name__}: {exc}")
            return
        self._banner(self._recording_message())
        self._refresh_status()

    def _recording_message(self) -> str:
        return f"live transcription → {shorten(self.journal_path, self.size.width - 22)}"

    def _banner(self, message: str) -> None:
        self.query_one("#banner", Static).update(f"[dim]{message}[/]")

    def _fatal(self, message: str) -> None:
        self.query_one("#loading-progress", ProgressBar).display = False
        self.query_one(TranscriptLog).write(Text(f"error {message}", style="bold red"))
        self._banner("startup failed — press q to quit")

    # -- engine callbacks --------------------------------------------------
    # The engine calls these on the event loop, so they can touch widgets
    # directly - no call_from_thread marshalling.

    def _on_utterance(self, utterance: Utterance) -> None:
        self.query_one(TranscriptLog).add(utterance)

    def _on_error(self, message: str) -> None:
        self.query_one(TranscriptLog).write(Text(f"warn {message}", style="yellow"))

    def _on_rename(self, old: str, new: str, lines: int) -> None:
        """The diarizer decided two voices were one person.

        The transcript file is rewritten, but lines already scrolled past in
        the log are not - RichLog has no way to reach back into them - so this
        says what happened instead of silently disagreeing with the file.
        """
        self.query_one(TranscriptLog).note(
            f"— {old} was {new}; {lines} earlier line(s) relabelled"
        )

    def _refresh_status(self) -> None:
        status = self.engine.status()
        self.query_one(StatusBar).render_status(status)
        self.query_one("#loading-progress", ProgressBar).display = bool(status.loading)
        if self.discarded:
            self._banner("discarding session…")
            return
        if self._finishing:
            message = (
                f"Recording stopped — {status.loading.lower()}; "
                f"{status.backlog} speech segments buffered"
                if status.loading else
                f"Recording stopped — finishing {status.backlog} queued speech segments…"
            )
            self._banner(message)
            return
        if status.error:
            self._banner("Recording stopped — model loading failed; see error below")
            return
        if status.loading:
            state = "Paused" if status.paused else "Recording — buffering speech"
            prefix = f"{state}. " if status.running else ""
            self._banner(
                f"{prefix}{status.loading}… {clock(status.loading_elapsed)} elapsed; "
                f"{status.backlog} queued"
            )
            self._pipeline_banner = True
        elif (status.catching_up or status.backlog > 3) and not status.paused:
            self._banner(
                f"Recording — catching up: {status.backlog} speech segments remaining"
            )
            self._pipeline_banner = True
        elif self._pipeline_banner:
            self._banner(
                "paused — audio is discarded while paused"
                if status.paused else self._recording_message()
            )
            self._pipeline_banner = False

    # -- actions -----------------------------------------------------------

    def action_pause(self) -> None:
        paused = self.engine.toggle_pause()
        self._banner(
            "paused — audio is discarded while paused"
            if paused
            else self._recording_message()
        )

    def action_yank(self) -> None:
        """The transcript so far, onto the clipboard, without stopping.

        For pasting into notes or an assistant while the meeting is still
        going - and the only way to get plaintext mid-session when the vault
        is on. Goes out as OSC 52, so it reaches the system clipboard even
        over ssh, on terminals that support it.
        """
        text = self.engine.transcript()
        if not text:
            self._banner("nothing to copy yet")
            return
        self.copy_to_clipboard(text)
        lines = self.engine.status().utterances
        self._banner(f"copied {lines} line(s) so far to clipboard")

    def copy_to_clipboard(self, text: str) -> None:
        super().copy_to_clipboard(text)
        self._banner("copied to clipboard")

    def action_rename(self) -> None:
        field = self.query_one("#rename", Input)
        field.add_class("visible")
        field.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        field = event.input
        field.remove_class("visible")
        field.value = ""
        self.query_one(TranscriptLog).focus()

        pair = _parse_rename(event.value)
        if pair is None:
            self._banner("rename needs the form old=new, e.g. spk1=Ana")
            return
        old, new = pair
        changed = self.engine.rename_speaker(old, new)
        self._banner(f"renamed {old} → {new} in {changed} line(s)")

    def _on_update_available(self, notice: UpdateNotice) -> None:
        # The daemon may finish after the app has closed. Marshal widget
        # access onto Textual's loop while it is still running.
        with contextlib.suppress(RuntimeError):
            self.call_from_thread(self._show_update, notice)

    def _show_update(self, notice: UpdateNotice) -> None:
        self.query_one(TranscriptLog).note(notice.message)

    async def _pull_remote(self) -> None:
        """Fetch what other machines pushed, while the model loads.

        Failure here is a dim note, never a problem: recording does not need
        the network, and the close-time sync retries the whole exchange.
        """
        from .sync import SyncError, pull_sessions

        try:
            message = await asyncio.to_thread(
                pull_sessions,
                Path(self.config.sessions_dir),
                self.config.storage.git_remote,
            )
        except SyncError as exc:
            self.query_one(TranscriptLog).note(f"— sync: {exc} (will retry on quit)")
            return
        if "session" in message:  # only news is worth a line in the transcript
            self.query_one(TranscriptLog).note(f"— {message}")

    async def action_quit(self) -> None:
        if self._finishing:
            return
        if self.journal_path is None:  # nothing recorded to name
            await self.action_finish()
            return

        def answered(answer: str | Leave | None) -> None:
            if answer is Leave.DISCARD:
                self.discarded = True
                self.run_worker(self.action_finish())
            elif answer is not None:
                self.run_worker(self.action_finish(answer))

        self.push_screen(NameScreen(Path(self.config.sessions_dir)), answered)

    async def action_finish(self, name: str = "") -> None:
        # Awaiting the drain keeps the UI painting while the last few segments
        # finish transcribing, instead of freezing on the way out.
        self._finishing = True
        self._banner(
            "discarding session…" if self.discarded
            else "stopping recording; finishing buffered speech…"
        )
        ending = self.engine.discard() if self.discarded else self.engine.stop()
        stopping = asyncio.create_task(ending, name="stop-recording")
        if self._pull_worker is not None:
            # A pull still in flight finishes first: quitting mid-rebase would
            # leave the repo for the close-time sync to untangle.
            with contextlib.suppress(Exception):
                await self._pull_worker
        path = await stopping
        if path and name:
            path = file_session(path, Path(self.config.sessions_dir), name)
        self.exit(path)
