from dataclasses import dataclass, field
from typing import List, Tuple, Literal #literal c une liste qui peut prendre que certaines valeurs
from .constants import (
    GRID_HEIGHT,
    CUBE_STATE_START,
)
EnemyType = Literal[
    "coily_egg",
    "coily_snake",
    "red_ball",
    "green_ball",
    "slick",
    "sam",
    "ugg",
    "wrong_way",
]
DiscSide = Literal["left", "right"]

@dataclass
class Disc:
    row: int            # rangée où est le disque
    side: DiscSide      # "left" ou "right"
    active: bool = True

@dataclass
class Enemy:
    row: int
    col: int
    type: EnemyType
    active: bool = True  # si jamais on veut désactiver temporairement

@dataclass
class GameState:
    # grid[row][col] = 0 / 1 / 2 (start/intermediate/final)
    grid: List[List[int]] = field(default_factory=list) # grid est un attribut qui quontient une liste de liste d'entiers et on initialise cette liste avec une  nouvelle liste vide par défaut
    qbert_pos: Tuple[int, int] = (0, 0)
    level: int = 1
    round: int = 1  # round courant dans le niveau (1..4)
    score: int = 0
    lives: int = 3
    round_complete: bool = False
    game_over: bool = False
    freeze_timer: int = 0  # nombre de steps pendant lesquels les ennemis sont gelés (green ball)
    enemies: List[Enemy] = field(default_factory=list) # field permet de créer des listes différentes pour chaque game state 
    discs: list[Disc] = field(default_factory=list) 
    def copy(self):
        new_grid = [row.copy() for row in self.grid]
        return GameState(
            grid=new_grid,
            qbert_pos=self.qbert_pos,
            level=self.level,
            round=self.round,
            score=self.score,
            lives=self.lives,
            round_complete=self.round_complete,
            game_over=self.game_over,
            freeze_timer=self.freeze_timer,
            enemies=[Enemy(e.row, e.col, e.type, e.active) for e in self.enemies],
            discs=[Disc(d.row, d.side, d.active) for d in self.discs],
        )

def create_initial_grid():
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