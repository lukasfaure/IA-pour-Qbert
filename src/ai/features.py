from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np

from game.state import GameState
from game.constants import (
    CUBE_STATE_FINAL,
    CUBE_STATE_START,
    GRID_HEIGHT,
)

_VALID_MASK = np.tri(GRID_HEIGHT, GRID_HEIGHT, 0, dtype=bool)
_VALID_COUNT = int(_VALID_MASK.sum())
_DQN_CHANNELS = 7


def _count_final_cubes(state: GameState) -> int:
    """Nombre de cubes en état FINAL sur la pyramide."""
    count = 0
    for row in state.grid:
        for v in row:
            if v == CUBE_STATE_FINAL:
                count += 1
    return count


def _bin_final_cubes(n_final: int) -> int:
    """
    Discrétise le nombre de cubes finalisés :
      0 : peu (début de partie)
      1 : milieu
      2 : presque fini
    """
    if n_final < 10:
        return 0
    if n_final < 20:
        return 1
    return 2


def _nearest_enemy_info(state: GameState) -> Tuple[int, int, int]:
    """
    Renvoie (dist_bin, dr_code, dc_code) pour l'ennemi actif le plus proche.

      - dist_bin ∈ {0,1,2,3}  : distance de Manhattan bornée
      - dr_code ∈ {0,1,2}     : ennemi au-dessus / même ligne / en dessous
      - dc_code ∈ {0,1,2}     : ennemi à gauche / même col / à droite
    Si aucun ennemi actif : on renvoie une distance grande et neutre.
    """
    qr, qc = state.qbert_pos
    dmin = 999
    best_dr = 0
    best_dc = 0

    for e in state.enemies:
        if not e.active:
            continue
        dr = e.row - qr
        dc = e.col - qc
        d = abs(dr) + abs(dc)
        if d < dmin:
            dmin = d
            best_dr = dr
            best_dc = dc

    if dmin == 999:
        # pas d'ennemi : on met une distance "loin" et direction neutre
        dist_bin = 3
        dr_code = 1  # "même ligne"
        dc_code = 1  # "même colonne"
    else:
        # distance discrétisée
        if dmin <= 1:
            dist_bin = 0
        elif dmin <= 2:
            dist_bin = 1
        elif dmin <= 4:
            dist_bin = 2
        else:
            dist_bin = 3

        # encode dr : -1 -> 0 (ennemi au-dessus), 0 -> 1, +1 -> 2 (en dessous)
        if best_dr < 0:
            dr_code = 0
        elif best_dr == 0:
            dr_code = 1
        else:
            dr_code = 2

        # encode dc : -1 -> 0 (à gauche), 0 -> 1, +1 -> 2 (à droite)
        if best_dc < 0:
            dc_code = 0
        elif best_dc == 0:
            dc_code = 1
        else:
            dc_code = 2

    return dist_bin, dr_code, dc_code


def extract_state(state: GameState) -> Tuple[int, ...]:
    """
    État compact pour le Q-learning :

      (q_row, q_col, final_bin, dist_bin, dr_code, dc_code)

    - q_row, q_col : position actuelle
    - final_bin    : niveau d'avancement de la pyramide
    - dist_bin     : distance approx. du danger
    - dr_code      : ennemi plutôt au-dessus / même ligne / en dessous
    - dc_code      : ennemi plutôt à gauche / même colonne / à droite
    """
    qr, qc = state.qbert_pos
    n_final = _count_final_cubes(state)
    final_bin = _bin_final_cubes(n_final)
    dist_bin, dr_code, dc_code = _nearest_enemy_info(state)

    # Validité des 4 actions (1 = mène sur la pyramide, 0 = tombe)
    def is_valid_move(row, col, action):
        if action == "up_left":
            nr, nc = row - 1, col - 1
        elif action == "up_right":
            nr, nc = row - 1, col
        elif action == "down_left":
            nr, nc = row + 1, col
        else:  # down_right
            nr, nc = row + 1, col + 1

        # Vérifier bornes par rapport à la grille
        if nr < 0 or nr >= len(state.grid) or nc < 0 or nc > nr:
            for disc in state.discs:
                if not disc.active:
                    continue
                if action == "up_left" and disc.side == "left" and row == disc.row and col == 0:
                    return 1
                if action == "up_right" and disc.side == "right" and row == disc.row and col == row:
                    return 1
            return 0
        return 1

    valid_ul = is_valid_move(qr, qc, "up_left")
    valid_ur = is_valid_move(qr, qc, "up_right")
    valid_dl = is_valid_move(qr, qc, "down_left")
    valid_dr = is_valid_move(qr, qc, "down_right")

    # Indique si l'ennemi proche est d'un type potentiellement mortel
    deadly_types = {"coily_snake", "red_ball", "ugg", "wrong_way"}
    nearest_deadly = 0
    # Recompute nearest enemy type-aware
    dmin = 999
    for e in state.enemies:
        if not e.active:
            continue
        dr = e.row - qr
        dc = e.col - qc
        d = abs(dr) + abs(dc)
        if d < dmin:
            dmin = d
            nearest_deadly = 1 if e.type in deadly_types else 0

    return (
        qr, qc, final_bin, dist_bin, dr_code, dc_code,
        valid_ul, valid_ur, valid_dl, valid_dr, nearest_deadly
    )


class FeatureExtractor:
    """
    Extracteur d'états DQN avec frame stacking.

    Sortie: (channels * stack, height, width).
    """

    def __init__(self, stack_size: int = 4) -> None:
        if stack_size <= 0:
            raise ValueError("stack_size doit être >= 1.")
        self.stack_size = stack_size
        self._frames: deque[np.ndarray] = deque(maxlen=stack_size)

    def reset(self, state: GameState) -> np.ndarray:
        frame = self._build_dqn_frame(state)
        self._frames.clear()
        for _ in range(self.stack_size):
            self._frames.append(frame)
        return self._stack_frames()

    def step(self, state: GameState) -> np.ndarray:
        frame = self._build_dqn_frame(state)
        if not self._frames:
            for _ in range(self.stack_size):
                self._frames.append(frame)
        else:
            self._frames.append(frame)
        return self._stack_frames()

    def _stack_frames(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)

    @staticmethod
    def _build_dqn_frame(state: GameState) -> np.ndarray:
        """
        Etat 2D pour le DQN (7x7), canaux:
        0: vide (hors pyramide)
        1: cubes non visités
        2: cubes visités
        3: Q*bert
        4: ennemis mortels
        5: disques actifs
        6: cibles bonus
        """
        frame = np.zeros((_DQN_CHANNELS, GRID_HEIGHT, GRID_HEIGHT), dtype=np.float32)

        frame[0, ~_VALID_MASK] = 1.0

        grid_values = np.full((GRID_HEIGHT, GRID_HEIGHT), -1, dtype=np.int8)
        if state.grid:
            flat_values = np.fromiter(
                (v for row in state.grid for v in row),
                dtype=np.int8,
                count=_VALID_COUNT,
            )
            grid_values[_VALID_MASK] = flat_values

        unvisited = (grid_values == CUBE_STATE_START) & _VALID_MASK
        visited = (grid_values != CUBE_STATE_START) & _VALID_MASK
        frame[1, unvisited] = 1.0
        frame[2, visited] = 1.0

        qr, qc = state.qbert_pos
        if 0 <= qr < GRID_HEIGHT and 0 <= qc <= qr:
            frame[3, qr, qc] = 1.0

        deadly_types = {"coily_snake", "ugg", "wrong_way"}
        deadly = [e for e in state.enemies if e.active and e.type in deadly_types]
        if deadly:
            rows = np.fromiter((e.row for e in deadly), dtype=np.int64)
            cols = np.fromiter((e.col for e in deadly), dtype=np.int64)
            valid = (rows >= 0) & (rows < GRID_HEIGHT) & (cols >= 0) & (cols <= rows)
            rows = rows[valid]
            cols = cols[valid]
            if rows.size:
                frame[4, rows, cols] = 1.0

        discs = [d for d in state.discs if d.active]
        if discs:
            rows = np.fromiter((d.row for d in discs), dtype=np.int64)
            cols = np.fromiter(
                (0 if d.side == "left" else d.row for d in discs), dtype=np.int64
            )
            valid = (rows >= 0) & (rows < GRID_HEIGHT) & (cols >= 0) & (cols <= rows)
            rows = rows[valid]
            cols = cols[valid]
            if rows.size:
                frame[5, rows, cols] = 1.0

        bonus_types = {"green_ball", "slick", "sam"}
        bonus = [e for e in state.enemies if e.active and e.type in bonus_types]
        if bonus:
            rows = np.fromiter((e.row for e in bonus), dtype=np.int64)
            cols = np.fromiter((e.col for e in bonus), dtype=np.int64)
            valid = (rows >= 0) & (rows < GRID_HEIGHT) & (cols >= 0) & (cols <= rows)
            rows = rows[valid]
            cols = cols[valid]
            if rows.size:
                frame[6, rows, cols] = 1.0

        return frame


def flip_state_horizontal(state: np.ndarray) -> np.ndarray:
    arr = np.asarray(state, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError("flip_state_horizontal attend un array (C, H, W).")
    _, height, width = arr.shape
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    mirror_cols = np.where(cols <= rows, rows - cols, cols)
    return np.take_along_axis(arr, mirror_cols[None, ...], axis=2)
