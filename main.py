import pygame
import numpy as np
import sys

# Constants
FRACTAL_SIZE = 600
WIDTH, HEIGHT = FRACTAL_SIZE * 2, FRACTAL_SIZE
MAX_ITER = 80 # Reduced slightly for real-time responsiveness on side-by-side

# Colors
def get_color(n):
    if n == MAX_ITER:
        return (0, 0, 0)
    
    # Smooth coloring algorithm with a premium palette
    colors = [
        (0, 7, 100),    # Dark blue
        (32, 107, 203), # Blue
        (237, 255, 255),# White/Cyan
        (255, 170, 0),  # Orange
        (20, 2, 0)      # Near Black
    ]
    
    # Normalize n to [0, 1]
    t = n / MAX_ITER
    num_colors = len(colors)
    idx1 = int(t * (num_colors - 1))
    idx2 = min(idx1 + 1, num_colors - 1)
    frac = (t * (num_colors - 1)) - idx1
    
    def lerp(a, b, f):
        return int(a + (b - a) * f)
    
    r = lerp(colors[idx1][0], colors[idx2][0], frac)
    g = lerp(colors[idx1][1], colors[idx2][1], frac)
    b = lerp(colors[idx1][2], colors[idx2][2], frac)
    
    return (r, g, b)

# Create a color map for faster rendering
COLOR_MAP = np.array([get_color(i) for i in range(MAX_ITER + 1)], dtype=np.uint8)

def compute_mandelbrot(x_min, x_max, y_min, y_max, width, height, max_iter):
    x = np.linspace(x_min, x_max, width)
    y = np.linspace(y_min, y_max, height)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    Z = np.zeros_like(C)
    iterations = np.full(C.shape, max_iter, dtype=int)
    mask = np.full(C.shape, True, dtype=bool)

    for i in range(max_iter):
        Z[mask] = Z[mask] * Z[mask] + C[mask]
        escaped = np.abs(Z) > 2
        just_escaped = mask & escaped
        iterations[just_escaped] = i
        mask &= ~escaped
        if not np.any(mask):
            break
            
    return iterations

def compute_julia(c, x_min, x_max, y_min, y_max, width, height, max_iter):
    x = np.linspace(x_min, x_max, width)
    y = np.linspace(y_min, y_max, height)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y
    iterations = np.full(Z.shape, max_iter, dtype=int)
    mask = np.full(Z.shape, True, dtype=bool)

    for i in range(max_iter):
        Z[mask] = Z[mask] * Z[mask] + c
        escaped = np.abs(Z) > 2
        just_escaped = mask & escaped
        iterations[just_escaped] = i
        mask &= ~escaped
        if not np.any(mask):
            break
            
    return iterations

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Mandelbrot (Left) & Julia (Right) Explorer")
    clock = pygame.time.Clock()
    
    try:
        font = pygame.font.SysFont("Arial", 16)
    except:
        font = None

    # Mandelbrot view parameters
    m_x_min, m_x_max = -2.1, 0.6
    m_y_min, m_y_max = -1.35, 1.35
    
    # Julia view parameters
    j_x_min, j_x_max = -1.8, 1.8
    j_y_min, j_y_max = -1.8, 1.8

    julia_c = 0j
    
    # Pre-render Mandelbrot since it only changes if we add zoom later
    print("Pre-rendering Mandelbrot...")
    m_iters = compute_mandelbrot(m_x_min, m_x_max, m_y_min, m_y_max, FRACTAL_SIZE, FRACTAL_SIZE, MAX_ITER)
    m_colors = COLOR_MAP[m_iters]
    m_surface = pygame.surfarray.make_surface(np.transpose(m_colors, (1, 0, 2)))
    
    j_surface = pygame.Surface((FRACTAL_SIZE, FRACTAL_SIZE))
    
    last_mouse_pos = (-1, -1)
    
    while True:
        # 1. Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # 2. Logic: Update Julia sequence based on mouse position over Mandelbrot
        mx, my = pygame.mouse.get_pos()
        if mx != last_mouse_pos[0] or my != last_mouse_pos[1]:
            last_mouse_pos = (mx, my)
            
            # If mouse is on the left half (Mandelbrot side)
            if 0 <= mx < FRACTAL_SIZE:
                # Map mouse position to Mandelbrot complex plane
                cx = m_x_min + (mx / FRACTAL_SIZE) * (m_x_max - m_x_min)
                cy = m_y_min + (my / FRACTAL_SIZE) * (m_y_max - m_y_min)
                julia_c = cx + 1j * cy
            
            # Re-compute Julia side
            j_iters = compute_julia(julia_c, j_x_min, j_x_max, j_y_min, j_y_max, FRACTAL_SIZE, FRACTAL_SIZE, MAX_ITER)
            j_colors = COLOR_MAP[j_iters]
            j_temp_surf = pygame.surfarray.make_surface(np.transpose(j_colors, (1, 0, 2)))
            j_surface.blit(j_temp_surf, (0, 0))

        # 3. Draw
        screen.blit(m_surface, (0, 0))
        screen.blit(j_surface, (FRACTAL_SIZE, 0))
        
        # Overlays
        if font:
            # Titles
            m_label = font.render("Mandelbrot Set (Move mouse here)", True, (255, 255, 255))
            screen.blit(m_label, (10, 10))
            
            j_label = font.render(f"Julia Set for c = {julia_c.real:.3f} + {julia_c.imag:.3f}i", True, (255, 255, 255))
            screen.blit(j_label, (FRACTAL_SIZE + 10, 10))
            
            # Coordinate under cursor
            if 0 <= mx < FRACTAL_SIZE:
                cx = m_x_min + (mx / FRACTAL_SIZE) * (m_x_max - m_x_min)
                cy = m_y_min + (my / FRACTAL_SIZE) * (m_y_max - m_y_min)
                coord_text = f"c: {cx:.4f} + {cy:.4f}i"
                coord_surf = font.render(coord_text, True, (200, 255, 200))
                screen.blit(coord_surf, (10, HEIGHT - 25))

        # Vertical separator
        pygame.draw.line(screen, (100, 100, 100), (FRACTAL_SIZE, 0), (FRACTAL_SIZE, HEIGHT), 2)

        pygame.display.flip()
        clock.tick(60)

if __name__ == "__main__":
    main()
