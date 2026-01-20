from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pygame


def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "src").is_dir() and (candidate / "requirements.txt").is_file():
            return candidate
    return start.parent


def _first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


@dataclass(slots=True)
class AudioManager:
    enabled: bool = True
    music_volume: float = 0.25
    sfx_volume: float = 0.6
    game_over_delay_ms: int = 250

    _music_path: Path | None = None
    _sfx_round_complete: pygame.mixer.Sound | None = None
    _sfx_over2: pygame.mixer.Sound | None = None
    _sfx_game_over: pygame.mixer.Sound | None = None
    _ready: bool = False
    _pending_game_over_at_ms: int | None = None

    def init(self) -> None:
        if not self.enabled:
            return

        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init()
            self._ready = True
        except Exception:
            self._ready = False
            self.enabled = False

    def load_default_assets(self) -> None:
        if not self.enabled:
            return
        if not self._ready:
            self.init()
        if not self._ready:
            return

        repo_root = _find_repo_root(Path(__file__).resolve())
        audio_dir = repo_root / "assets" / "audio"

        self._music_path = _first_existing([audio_dir / "background.mp3"])

        round_path = _first_existing([audio_dir / "round_complete.mp3"])
        if round_path is not None:
            try:
                self._sfx_round_complete = pygame.mixer.Sound(round_path.as_posix())
                self._sfx_round_complete.set_volume(self.sfx_volume)
            except Exception:
                self._sfx_round_complete = None

        over2_path = _first_existing([audio_dir / "over2.mp3"])
        if over2_path is not None:
            try:
                self._sfx_over2 = pygame.mixer.Sound(over2_path.as_posix())
                self._sfx_over2.set_volume(self.sfx_volume)
            except Exception:
                self._sfx_over2 = None

        game_over_path = _first_existing([audio_dir / "game_over.mp3"])
        if game_over_path is not None:
            try:
                self._sfx_game_over = pygame.mixer.Sound(game_over_path.as_posix())
                self._sfx_game_over.set_volume(self.sfx_volume)
            except Exception:
                self._sfx_game_over = None

    def start_music(self) -> None:
        if not self.enabled:
            return
        if not self._ready:
            self.init()
        if not self._ready:
            return
        if pygame.mixer.music.get_busy():
            return
        if self._music_path is None:
            self.load_default_assets()
        if self._music_path is None:
            return

        try:
            pygame.mixer.music.load(self._music_path.as_posix())
            pygame.mixer.music.set_volume(self.music_volume)
            pygame.mixer.music.play(-1)
        except Exception:
            pass

    def stop_music(self) -> None:
        if not self.enabled or not self._ready:
            return
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

    def play_round_complete(self) -> None:
        if not self.enabled or not self._ready:
            return
        if self._sfx_round_complete is None:
            return
        try:
            self._sfx_round_complete.play()
        except Exception:
            pass

    def play_game_over(self) -> None:
        if not self.enabled or not self._ready:
            return
        if self._sfx_game_over is None:
            return
        try:
            self._sfx_game_over.play()
        except Exception:
            pass

    def play_game_over_sequence(self) -> None:
        if not self.enabled:
            return
        if not self._ready:
            self.init()
        if not self._ready:
            return
        if self._sfx_over2 is None and self._sfx_game_over is None:
            self.load_default_assets()

        now = pygame.time.get_ticks()
        played_first = False
        if self._sfx_over2 is not None:
            try:
                self._sfx_over2.play()
                played_first = True
            except Exception:
                played_first = False

        if played_first and self._sfx_game_over is not None:
            self._pending_game_over_at_ms = now + max(0, int(self.game_over_delay_ms))
        else:
            self._pending_game_over_at_ms = None
            self.play_game_over()

    def update(self) -> None:
        if not self.enabled or not self._ready:
            return
        if self._pending_game_over_at_ms is None:
            return
        if pygame.time.get_ticks() < self._pending_game_over_at_ms:
            return
        self._pending_game_over_at_ms = None
        self.play_game_over()
