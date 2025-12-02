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
    """
    afficher l'état du jeu (GameState) avec Pygame.
    Aucun calcul de logique ici, uniquement du dessin.
    """

    def __init__(self, screen: pygame.Surface) -> None:
        self.screen = screen
        self.font = pygame.font.SysFont("arial", 24)
        self.big_font = pygame.font.SysFont("arial", 36, bold=True)

    # ------------------------------------------------------------------    
    # API 
    # ------------------------------------------------------------------
    def draw(self, state: GameState) -> None:
        """Efface l'écran et dessine entièrement la scène."""
        self.screen.fill(COLOR_BG)

        self._draw_pyramid(state)
        self._draw_qbert(state)
        self._draw_enemies(state)
        self._draw_discs(state)
        self._draw_hud(state)

        pygame.display.flip()

    # ------------------------------------------------------------------    
    # Dessins détaillés
    # ------------------------------------------------------------------
    def _draw_pyramid(self, state: GameState) -> None:
        """
        Dessine la pyramide de cubes du bas vers le haut,
        pour que les rangées supérieures recouvrent les inférieures.
        """
        for row_index in reversed(range(len(state.grid))):
            row = state.grid[row_index]
            for col_index, cube_state in enumerate(row):
                x, y = project3D(row_index, col_index)
                self._draw_cube(x, y, cube_state)

    def _draw_qbert(self, state: GameState) -> None:
        q_row, q_col = state.qbert_pos
        x, y = project3D(q_row, q_col)
        pygame.draw.circle(self.screen, COLOR_QBERT, (x, y - 10), 15)

    def _draw_enemies(self, state: GameState) -> None:
        for enemy in state.enemies:
            if enemy.active:
                self._draw_enemy(enemy)

    def _draw_discs(self, state: GameState) -> None:
        for disc in state.discs:
            if disc.active:
                self._draw_disc(disc)

    # ------------------------------------------------------------------    
    # Formes élémentaires
    # ------------------------------------------------------------------
    def _cube_colors_for_state(self, cube_state: int) -> tuple[int, int, int]:
        """Renvoie la couleur de la face supérieure en fonction de l'état du cube."""
        if cube_state == 0:  # START
            return COLOR_CUBE_BASE
        if cube_state == 1:  # INTERMEDIATE
            return COLOR_CUBE_INTERMEDIATE
        return COLOR_CUBE_FINAL  # FINAL


    def _draw_cube(self, x: int, y: int, cube_state: int) -> None:
        """
        Dessine un cube isométrique en supposant que (x, y) est
        le centre de la face supérieure.
        """

        w = CUBE_WIDTH
        h = CUBE_HEIGHT  

        # 1) Face du dessus : un losange
        top    = (x,         y - h // 2)
        right  = (x + w // 2, y)
        bottom = (x,         y + h // 2)
        left   = (x - w // 2, y)

        # 2) Faces latérales : on ajoute une profondeur vers le bas
        depth = h // 2 # profondeur des murs vers le bas

        side_left = [
            left,
            bottom,
            (bottom[0], bottom[1] + depth),
            (left[0],   left[1]   + depth),
        ]
        side_right = [
            right,
            bottom,
            (bottom[0], bottom[1] + depth),
            (right[0],  right[1]  + depth),
        ]

        top_color   = self._cube_colors_for_state(cube_state)
        shade_left  = tuple(max(0, c - 30) for c in top_color)
        shade_right = tuple(max(0, c - 60) for c in top_color)

        # 3) Dessin dans le bon ordre
        pygame.draw.polygon(self.screen, shade_left,  side_left)
        pygame.draw.polygon(self.screen, shade_right, side_right)
        pygame.draw.polygon(self.screen, top_color,   [top, right, bottom, left])
        pygame.draw.polygon(self.screen, COLOR_OUTLINE, [top, right, bottom, left], 2)  
        
    def _draw_enemy(self, enemy: Enemy) -> None:
        x, y = project3D(enemy.row, enemy.col)

        if enemy.type == "coily_egg":
            color = (180, 0, 180)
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

        elif enemy.type in ("slick", "sam"):
            # Slick & Sam : petits lutins verts/violets, ici en vert clair
            color = (120, 255, 120)
            pygame.draw.circle(self.screen, color, (x, y - 5), 11)

        elif enemy.type == "ugg":
            # Ugg : monstre violet sur le côté gauche
            color = (180, 0, 180)
            pygame.draw.polygon(
                self.screen,
                color,
                [
                    (x,     y - 8),
                    (x + 10, y),
                    (x,     y + 10),
                    (x - 10, y),
                ],
            )

        elif enemy.type == "wrong_way":
            # Wrong-way : monstre rouge/orange sur le côté droit
            color = (220, 80, 0)
            pygame.draw.polygon(
                self.screen,
                color,
                [
                    (x,     y - 8),
                    (x + 10, y),
                    (x,     y + 10),
                    (x - 10, y),
                ],
            )

    def _draw_disc(self, disc: Disc) -> None:
        # On ancre le disque sur la rangée donnée, à gauche ou à droite
        row = disc.row
        if disc.side == "left":
            col = 0
            x, y = project3D(row, col)
            x -= 80  # décalage vers la gauche
        else:  # "right"
            col = row
            x, y = project3D(row, col)
            x += 80  # décalage vers la droite

        # Disque jaune avec bord blanc
        pygame.draw.circle(self.screen, (220, 200, 0), (x, y), 18)
        pygame.draw.circle(self.screen, (255, 255, 255), (x, y), 18, 2)

    def _draw_hud(self, state: GameState) -> None:
        score_surf = self.font.render(f"SCORE  {state.score}", True, COLOR_TEXT)
        level_surf = self.font.render(f"LEVEL  {state.level}", True, COLOR_TEXT)
        lives_surf = self.font.render(f"LIVES  {state.lives}", True, COLOR_TEXT)

        self.screen.blit(score_surf, (20, 20))
        self.screen.blit(level_surf, (20, 50))
        self.screen.blit(lives_surf, (20, 80))

        message = None
        if state.game_over:
            message = "GAME OVER"
        elif state.round_complete:
            message = "ROUND COMPLETE"

        if message:
            msg_surf = self.big_font.render(message, True, COLOR_TEXT)
            rect = msg_surf.get_rect(center=(self.screen.get_width() // 2, 40))
            self.screen.blit(msg_surf, rect)