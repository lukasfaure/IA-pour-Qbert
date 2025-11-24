
from dataclasses import dataclass, field
from typing import List, Tuple
from .constants import (
    GRID_HEIGHT,
    CUBE_STATE_START,
)

@dataclass
class GameState:
    # grid[row][col] = 0 / 1 / 2 (start/intermediate/final)
    grid: List[List[int]] = field(default_factory=list)
    qbert_pos: Tuple[int, int] = (0, 0)
    level: int = 1
    score: int = 0
    lives: int = 3
    round_complete: bool = False
    game_over: bool = False

    def copy(self) -> "GameState":
        new_grid = [row.copy() for row in self.grid]
        return GameState(
            grid=new_grid,
            qbert_pos=self.qbert_pos,
            level=self.level,
            score=self.score,
            lives=self.lives,
            round_complete=self.round_complete,
            game_over=self.game_over,
        )

def create_initial_grid() -> list[list[int]]:
    """
    Crée une grille pour la pyramide :
    - row 0 : 1 cube
    - row 1 : 2 cubes
    ...
    - row 6 : 7 cubes
    Toutes les cases commencent en état START.
    """
    grid = []
    for r in range(GRID_HEIGHT):
        row = [CUBE_STATE_START for _ in range(r + 1)]
        grid.append(row)
    return grid