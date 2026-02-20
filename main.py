import pygame
import numpy as np
import sys
from numba import njit, prange

# Constants
FRACTAL_SIZE = 600
WIDTH, HEIGHT = FRACTAL_SIZE * 2, FRACTAL_SIZE
MAX_ITER = 256  # Significantly increased thanks to Numba performance

# --- Optimized Fractal Computations with Numba ---

@njit(parallel=True)
def compute_mandelbrot_numba(x_min, x_max, y_min, y_max, width, height, max_iter):
    iters = np.empty((width, height), dtype=np.int32)
    dx = (x_max - x_min) / width
    dy = (y_max - y_min) / height
    
    for i in prange(width):
        for j in range(height):
            cx = x_min + i * dx
            cy = y_min + j * dy
            
            zx, zy = 0.0, 0.0
            n = 0
            while zx*zx + zy*zy <= 4.0 and n < max_iter:
                zx_new = zx*zx - zy*zy + cx
                zy = 2.0*zx*zy + cy
                zx = zx_new
                n += 1
            iters[i, j] = n
    return iters

@njit(parallel=True)
def compute_julia_numba(cr, ci, x_min, x_max, y_min, y_max, width, height, max_iter):
    iters = np.empty((width, height), dtype=np.int32)
    dx = (x_max - x_min) / width
    dy = (y_max - y_min) / height
    
    for i in prange(width):
        for j in range(height):
            zx = x_min + i * dx
            zy = y_min + j * dy
            
            n = 0
            while zx*zx + zy*zy <= 4.0 and n < max_iter:
                zx_new = zx*zx - zy*zy + cr
                zy = 2.0*zx*zy + ci
                zx = zx_new
                n += 1
            iters[i, j] = n
    return iters

# --- Optimized Coloring ---

@njit(parallel=True)
def apply_palette_numba(iters, palette, max_iter):
    width, height = iters.shape
    output = np.empty((width, height, 3), dtype=np.uint8)
    num_colors = palette.shape[0]
    
    for i in prange(width):
        for j in range(height):
            n = iters[i, j]
            if n == max_iter:
                output[i, j, 0] = 0
                output[i, j, 1] = 0
                output[i, j, 2] = 0
            else:
                # Smooth mapping to palette
                t = n / max_iter
                val = t * (num_colors - 1)
                idx1 = int(val)
                idx2 = min(idx1 + 1, num_colors - 1)
                frac = val - idx1
                
                # Linear interpolation between palette colors
                for k in range(3):
                    c1 = palette[idx1, k]
                    c2 = palette[idx2, k]
                    output[i, j, k] = c1 + (c2 - c1) * frac
                    
    return output

# Define Palette as a numpy array for Numba
PALETTE = np.array([
    [0, 7, 100],    # Dark blue
    [32, 107, 203], # Blue
    [100, 200, 255],# Sky blue
    [237, 255, 255],# White/Cyan
    [255, 170, 0],  # Orange
    [50, 20, 0],    # Dark Brown
    [0, 0, 0]       # Black
], dtype=np.float64)

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Numba-Powered Fractal Explorer")
    clock = pygame.time.Clock()
    
    try:
        font = pygame.font.SysFont("Arial", 16, bold=True)
    except:
        font = None

    # View parameters
    m_x_min, m_x_max = -2.1, 0.6
    m_y_min, m_y_max = -1.35, 1.35
    j_x_min, j_x_max = -1.8, 1.8
    j_y_min, j_y_max = -1.8, 1.8

    # Warm up Numba and pre-render Mandelbrot
    print("Compiling shader-like functions and pre-rendering Mandelbrot...")
    m_iters = compute_mandelbrot_numba(m_x_min, m_x_max, m_y_min, m_y_max, FRACTAL_SIZE, FRACTAL_SIZE, MAX_ITER)
    m_rgb = apply_palette_numba(m_iters, PALETTE, MAX_ITER)
    m_surface = pygame.surfarray.make_surface(m_rgb)
    
    j_surface = pygame.Surface((FRACTAL_SIZE, FRACTAL_SIZE))
    julia_c = 0 + 0j
    last_julia_c = None

    print("Ready! Move mouse on the left side.")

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

        # 2. Logic: Update Julia sequence based on mouse position
        mx, my = pygame.mouse.get_pos()
        if 0 <= mx < FRACTAL_SIZE:
            cx = m_x_min + (mx / FRACTAL_SIZE) * (m_x_max - m_x_min)
            cy = m_y_min + (my / FRACTAL_SIZE) * (m_y_max - m_y_min)
            julia_c = complex(cx, cy)
        
        # Only recompute if c changed significantly (or at all)
        if julia_c != last_julia_c:
            j_iters = compute_julia_numba(julia_c.real, julia_c.imag, j_x_min, j_x_max, j_y_min, j_y_max, FRACTAL_SIZE, FRACTAL_SIZE, MAX_ITER)
            j_rgb = apply_palette_numba(j_iters, PALETTE, MAX_ITER)
            # surfarray expects (W, H, 3) where iters is often (H, W). 
            # Our numba loop uses (width, height) indexing so it matches surfarray's expectation directly.
            pygame.surfarray.blit_array(j_surface, j_rgb)
            last_julia_c = julia_c

        # 3. Draw
        screen.blit(m_surface, (0, 0))
        screen.blit(j_surface, (FRACTAL_SIZE, 0))
        
        # Labels and coordinates
        if font:
            # Info shadow
            title_msg = f"Julia Set c = {julia_c.real:+.4f} {julia_c.imag:+.4f}i"
            fps_msg = f"FPS: {clock.get_fps():.1f}"
            
            # Draw overlay backdrop
            pygame.draw.rect(screen, (0, 0, 0, 150), (10, 10, 300, 25))
            pygame.draw.rect(screen, (0, 0, 0, 150), (FRACTAL_SIZE + 10, 10, 350, 25))
            
            screen.blit(font.render("Mandelbrot Explorer", True, (255, 255, 255)), (15, 12))
            screen.blit(font.render(title_msg, True, (255, 200, 100)), (FRACTAL_SIZE + 15, 12))
            
            # FPS counter
            fps_surf = font.render(fps_msg, True, (100, 255, 100))
            screen.blit(fps_surf, (WIDTH - fps_surf.get_width() - 10, HEIGHT - 25))

        # Vertical separator
        pygame.draw.line(screen, (40, 40, 40), (FRACTAL_SIZE, 0), (FRACTAL_SIZE, HEIGHT), 2)

        pygame.display.flip()
        clock.tick(120)

if __name__ == "__main__":
    main()
