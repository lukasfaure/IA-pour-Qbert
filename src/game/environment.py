
from __future__ import annotations
from typing import Tuple
from .state import GameState, create_initial_grid
from .constants import (
    GRID_HEIGHT,
    CUBE_STATE_START,
    CUBE_STATE_FINAL,
)
import config

# Actions possibles pour l’instant
ACTIONS = ["up_left", "up_right", "down_left", "down_right"]

class QbertEnv:
    def __init__(self, level: int = 1):
        self.level = level
        self.state: GameState | None = None

    #API principale

    def reset(self) -> GameState:
        grid = create_initial_grid()
        qbert_pos = (0, 0)  # sommet
        self.state = GameState(
            grid=grid,
            qbert_pos=qbert_pos,
            level=self.level,
            score=0,
            lives=config.START_LIVES,
        )
        return self.state

    def step(self, action: str):
        """
        Applique une action pour Level 1 :
        - si mouvement valide -> Q*bert se déplace
        - si sortie pyramide -> (pour l’instant) mouvement ignoré
        - cube sur lequel il atterrit passe à la couleur finale
        - fin de round si tous les cubes sont au stade final
        """
        assert self.state is not None
        state = self.state

        # 1. calcul nouvelle position
        new_row, new_col = self._move_qbert(state.qbert_pos, action)
        if not self._is_valid_position(new_row, new_col):
            # dans le vrai jeu, Q*bert peut tomber et mourir
            # pour l’instant on ignore le mouvement
            new_row, new_col = state.qbert_pos

        state.qbert_pos = (new_row, new_col)

        # 2. modification de la couleur du cube (Level 1: direct final)
        reward = 0
        current_color = state.grid[new_row][new_col]
        if current_color != CUBE_STATE_FINAL:
            state.grid[new_row][new_col] = CUBE_STATE_FINAL
            reward += 25  # valeur arcade approximative
            state.score += 25

       
        # 4. vérification fin de round
        if self._all_cubes_final(state):
            state.round_complete = True
            reward += 500
            state.score += 500

        done = state.round_complete or state.game_over
        self.state = state
        return state, reward, done, {}

    # méthodes internes 

    def _move_qbert(self, pos: Tuple[int, int], action: str):
        row, col = pos
        if action == "up_left":
            return row - 1, col - 1
        elif action == "up_right":
            return row - 1, col
        elif action == "down_left":
            return row + 1, col
        elif action == "down_right":
            return row + 1, col + 1
        return row, col

    def _is_valid_position(self, row: int, col: int):
        if row < 0 or row >= GRID_HEIGHT:
            return False
        if col < 0 or col > row:
            return False
        return True

    def _all_cubes_final(self, state: GameState):
        for r in state.grid:
            for v in r:
                if v != CUBE_STATE_FINAL:
                    return False
        return True