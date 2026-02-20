import pygame
import numpy as np
import sys

# Constants
WIDTH, HEIGHT = 800, 800
MAX_ITER = 120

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
    pygame.display.set_caption("Mandelbrot & Julia Visualizer")
    clock = pygame.time.Clock()
    
    try:
        font = pygame.font.SysFont("Arial", 18)
    except:
        font = None

    # View parameters
    m_x_min, m_x_max = -2.1, 0.6
    m_y_min, m_y_max = -1.35, 1.35
    
    j_x_min, j_x_max = -1.8, 1.8
    j_y_min, j_y_max = -1.8, 1.8

    mode = "MANDELBROT"
    julia_c = 0j
    
    dirty = True
    dragging = False
    has_moved = False
    previous_mode = "MANDELBROT"
    
    fractal_surface = pygame.Surface((WIDTH, HEIGHT))
    
    print("Mandelbrot Visualizer Started")
    print("Controls:")
    print("- Left Click & Drag: Real-time Julia set preview")
    print("- Simple Left Click (in Julia mode): Return to Mandelbrot")
    print("- 'M' or Right Click: Return to Mandelbrot set")
    print("- ESC: Quit")

    while True:
        # 1. Handle Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: # Left click
                    dragging = True
                    has_moved = False
                    previous_mode = mode
                    
                    # Update c and preview Julia immediately
                    mx, my = event.pos
                    cx = m_x_min + (mx / WIDTH) * (m_x_max - m_x_min)
                    cy = m_y_min + (my / HEIGHT) * (m_y_max - m_y_min)
                    julia_c = cx + 1j * cy
                    
                    mode = "JULIA"
                    dirty = True
                
                elif event.button == 3: # Right click
                    mode = "MANDELBROT"
                    dirty = True
            
            elif event.type == pygame.MOUSEMOTION:
                if dragging:
                    # Check if actually moved significantly to distinguish from static click
                    has_moved = True
                    mx, my = event.pos
                    cx = m_x_min + (mx / WIDTH) * (m_x_max - m_x_min)
                    cy = m_y_min + (my / HEIGHT) * (m_y_max - m_y_min)
                    julia_c = cx + 1j * cy
                    mode = "JULIA"
                    dirty = True
            
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    # Toggle logic for "click again to switch back"
                    if not has_moved and previous_mode == "JULIA":
                        mode = "MANDELBROT"
                        dirty = True
                    
                    dragging = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_m:
                    mode = "MANDELBROT"
                    dirty = True
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # 2. Re-compute fractal if needed
        if dirty:
            if mode == "MANDELBROT":
                iters = compute_mandelbrot(m_x_min, m_x_max, m_y_min, m_y_max, WIDTH, HEIGHT, MAX_ITER)
            else:
                iters = compute_julia(julia_c, j_x_min, j_x_max, j_y_min, j_y_max, WIDTH, HEIGHT, MAX_ITER)
            
            img_array = COLOR_MAP[iters]
            img_array_swapped = np.transpose(img_array, (1, 0, 2))
            temp_surface = pygame.surfarray.make_surface(img_array_swapped)
            fractal_surface.blit(temp_surface, (0, 0))
            dirty = False

        # 3. Draw
        screen.blit(fractal_surface, (0, 0))
        
        if font:
            # Info overlay
            if mode == "MANDELBROT":
                msg = "Mandelbrot - Click & Drag to explore Julia"
            else:
                msg = f"Julia c={julia_c.real:.3f}+{julia_c.imag:.3f}i - Click to return"
            
            text_surf = font.render(msg, True, (255, 255, 255))
            bg_rect = text_surf.get_rect(topleft=(10, 10))
            pygame.draw.rect(screen, (0, 0, 0, 160), bg_rect.inflate(10, 6))
            screen.blit(text_surf, (10, 10))
            
            # Cursor coordinates
            mx, my = pygame.mouse.get_pos()
            # Map position to Mandelbrot plane for coordinate display (matches julia_c calculation)
            cx = m_x_min + (mx / WIDTH) * (m_x_max - m_x_min)
            cy = m_y_min + (my / HEIGHT) * (m_y_max - m_y_min)
            
            coord_text = f"{cx:.4f} + {cy:.4f}i"
            coord_surf = font.render(coord_text, True, (200, 255, 200))
            c_bg_rect = coord_surf.get_rect(bottomleft=(10, HEIGHT - 10))
            pygame.draw.rect(screen, (0, 0, 0, 160), c_bg_rect.inflate(10, 6))
            screen.blit(coord_surf, (10, HEIGHT - 10 - coord_surf.get_height()))

        pygame.display.flip()
        clock.tick(30)

if __name__ == "__main__":
    main()
