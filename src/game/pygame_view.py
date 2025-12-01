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
    COLOR_TEXT,
    CUBE_WIDTH,
    CUBE_HEIGHT,
)
from .state import GameState, Enemy, Disc

class PygameView:
    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.font = pygame.font.SysFont("courier", 24, bold=True)
        self.big_font = pygame.font.SysFont("courier", 40, bold=True)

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

        # dessiner les ennemis
        for enemy in state.enemies:
            self._draw_enemy(enemy)
        
        # dessiner les disques
        for disc in state.discs:
            if disc.active:
                self._draw_disc(disc)
            
        # affichage score / vies
        self._draw_hud(state)

        pygame.display.flip()


    def _draw_cube(self, x: int, y: int, state_value: int):
        # choisir la couleur de la face supérieure selon l'état
        if state_value == 0:
            top_color = COLOR_CUBE_BASE
        elif state_value == 1:
            top_color = COLOR_CUBE_INTERMEDIATE
        else:
            top_color = COLOR_CUBE_FINAL

        w = CUBE_WIDTH
        h = CUBE_HEIGHT

        # points du losange (face du dessus)
        top = (x, y - h // 2)
        right = (x + w // 2, y)
        bottom = (x, y + h // 2)
        left = (x - w // 2, y)

        
        # faces latérales (ombrage simple)
        side_left = [
            left,
            bottom,
            (bottom[0], bottom[1] + h // 2),
            (left[0], left[1] + h // 2),
        ]
        side_right = [
            right,
            bottom,
            (bottom[0], bottom[1] + h // 2),
            (right[0], right[1] + h // 2),
        ]

        # couleurs des faces
        shade_left = tuple(max(0, c - 30) for c in top_color)
        shade_right = tuple(max(0, c - 60) for c in top_color)

        # dessiner faces latérales
        pygame.draw.polygon(self.screen, shade_left, side_left)
        pygame.draw.polygon(self.screen, shade_right, side_right)
        # face du dessus
        pygame.draw.polygon(self.screen, top_color, [top, right, bottom, left])
        # contour
        pygame.draw.polygon(self.screen, COLOR_OUTLINE, [top, right, bottom, left], 2)
        
        
    def _draw_hud(self, state: GameState):
        score_surf = self.font.render(f"SCORE  {state.score}", True, COLOR_TEXT)
        level_surf = self.font.render(f"LEVEL  {state.level}", True, COLOR_TEXT)
        lives_surf = self.font.render(f"LIVES  {state.lives}", True, COLOR_TEXT)

        self.screen.blit(score_surf, (20, 20))
        self.screen.blit(level_surf, (20, 50))
        self.screen.blit(lives_surf, (20, 80))

        text = None
        if state.game_over:
            text = "GAME OVER"
        elif state.round_complete:
            text = "ROUND COMPLETE"

        if text:
            msg_surf = self.big_font.render(text, True, (255, 255, 0))
            rect = msg_surf.get_rect(center=(self.screen.get_width() // 2, 40))
            self.screen.blit(msg_surf, rect)
            
    def _draw_enemy(self, enemy: Enemy):
        from .state import Enemy as EnemyClass  # pour le type, si besoin
        x, y = project3D(enemy.row, enemy.col)

        if enemy.type == "coily_egg":
            color = (180, 0, 180)  # violet
            pygame.draw.circle(self.screen, color, (x, y - 5), 12)
        elif enemy.type == "coily_snake":
            color = (200, 0, 200)
            pygame.draw.circle(self.screen, color, (x, y - 5), 14)
            pygame.draw.circle(self.screen, color, (x - 10, y + 5), 8)
        elif enemy.type == "red_ball":
            color = (220, 0, 0)
            pygame.draw.circle(self.screen, color, (x, y - 5), 10)
        elif enemy.type == "green_ball":
            color = (0, 220, 0)
            pygame.draw.circle(self.screen, color, (x, y - 5), 10)
    
    def _draw_disc(self, disc: Disc):
        # on ancre le disque sur la rangée donnée, à gauche ou à droite
        row = disc.row
        if disc.side == "left":
            col = 0
            x, y = project3D(row, col)
            x -= 80  # décalage vers la gauche
        else:  # "right"
            col = row
            x, y = project3D(row, col)
            x += 80  # décalage vers la droite

        # disque jaune avec bord blanc
        import pygame
        pygame.draw.circle(self.screen, (220, 200, 0), (x, y), 18)
        pygame.draw.circle(self.screen, (255, 255, 255), (x, y), 18, 2)