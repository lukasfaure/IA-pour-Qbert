
from config import (
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    COLOR_BG,
    COLOR_QBERT,
    COLOR_CUBE_BASE,
    COLOR_CUBE_INTERMEDIATE,
    COLOR_CUBE_FINAL,
    COLOR_OUTLINE,
    GRID_HEIGHT,
)

# Dimensions des cubes à l’écran
CUBE_WIDTH = 70   # largeur 
CUBE_HEIGHT = 50  # hauteur 

# Position de la pyramide à l’écran
PYRAMID_TOP_X = WINDOW_WIDTH // 2
PYRAMID_TOP_Y = 100

# Types de couleur pour les cubes
CUBE_STATE_START = 0
CUBE_STATE_INTERMEDIATE = 1  # utile pour les niveaux avancés
CUBE_STATE_FINAL = 2


COLOR_BG = (0, 0, 32)              # fond très sombre bleu nuit
COLOR_OUTLINE = (30, 30, 80)       # contours des cubes

COLOR_CUBE_BASE = (40, 40, 160)    # face supérieure avant coloration
COLOR_CUBE_INTERMEDIATE = (0, 180, 200)
COLOR_CUBE_FINAL = (0, 255, 120)

COLOR_QBERT = (255, 166, 0)        # orange bien saturé
COLOR_TEXT = (255, 255, 0)         # jaune pour le HUD