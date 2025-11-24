from .constants import (
    CUBE_WIDTH,
    CUBE_HEIGHT,
    PYRAMID_TOP_X,
    PYRAMID_TOP_Y,
)

def project3D(row: int, col: int) -> tuple[int, int]:
    """
    row: 0..6
    col: 0..row
    Retourne le centre approximatif du cube à l’écran.
    """
    # Décalage horizontal : chaque cube est décalé de 0.5 en X par rapport à celui du dessus
    x = PYRAMID_TOP_X + (col - row / 2) * CUBE_WIDTH
    y = PYRAMID_TOP_Y + row * CUBE_HEIGHT
    return int(x), int(y)