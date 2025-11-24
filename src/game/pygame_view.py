# src/game/pygame_view.py
import pygame
from .geometry import project3D
from .constants import (
    COLOR_BG,
    COLOR_QBERT,
    COLOR_CUBE_BASE,
    COLOR_CUBE_INTERMEDIATE,
    COLOR_CUBE_FINAL,
    COLOR_OUTLINE,
    CUBE_WIDTH,
    CUBE_HEIGHT,
)
from .state import GameState

class PygameView:
    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.font = pygame.font.SysFont("arial", 24)

    def draw(self, state: GameState):
        self.screen.fill(COLOR_BG)

        # dessiner pyramide
        for r, row in enumerate(state.grid):
            for c, val in enumerate(row):
                x, y = project3D(r, c)
                self._draw_cube(x, y, val)

        # dessiner Q*bert
        q_row, q_col = state.qbert_pos
        qx, qy = project3D(q_row, q_col)
        pygame.draw.circle(self.screen, COLOR_QBERT, (qx, qy - 10), 15)

        # affichage score / vies
        self._draw_hud(state)

        pygame.display.flip()

    def _draw_cube(self, x: int, y: int, state: int):
        if state == 0:
            color = COLOR_CUBE_BASE
        elif state == 1:
            color = COLOR_CUBE_INTERMEDIATE
        else:
            color = COLOR_CUBE_FINAL

        # petit rectangle pour simplifier (on pourrait dessiner un cube isométrique)
        rect = pygame.Rect(0, 0, CUBE_WIDTH, CUBE_HEIGHT)
        rect.center = (x, y)
        pygame.draw.rect(self.screen, color, rect)
        pygame.draw.rect(self.screen, COLOR_OUTLINE, rect, 2)

    def _draw_hud(self, state: GameState):
        score_surf = self.font.render(f"Score: {state.score}", True, (255, 255, 255))
        level_surf = self.font.render(f"Level: {state.level}", True, (255, 255, 255))
        lives_surf = self.font.render(f"Vies: {state.lives}", True, (255, 255, 255))

        self.screen.blit(score_surf, (20, 20))
        self.screen.blit(level_surf, (20, 50))
        self.screen.blit(lives_surf, (20, 80))