import pygame
import numpy as np
import sys
from numba import njit, prange

# Constants
FRACTAL_SIZE = 600
WIDTH, HEIGHT = FRACTAL_SIZE * 2, FRACTAL_SIZE
MAX_ITER = 512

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
                t = n / max_iter
                val = t * (num_colors - 1)
                idx1 = int(val)
                idx2 = min(idx1 + 1, num_colors - 1)
                frac = val - idx1
                for k in range(3):
                    c1 = palette[idx1, k]
                    c2 = palette[idx2, k]
                    output[i, j, k] = c1 + (c2 - c1) * frac
    return output

PALETTE = np.array([
    [0, 7, 100],    # Dark blue
    [32, 107, 203], # Blue
    [100, 200, 255],# Sky blue
    [237, 255, 255],# White/Cyan
    [255, 170, 0],  # Orange
    [50, 20, 0],    # Dark Brown
    [0, 0, 0]       # Black
], dtype=np.float64)

class Camera:
    def __init__(self, x_min, x_max, y_min, y_max):
        self.initial_bounds = (x_min, x_max, y_min, y_max)
        self.reset()
        
    def reset(self):
        self.x_min, self.x_max, self.y_min, self.y_max = self.initial_bounds
        
    def zoom(self, factor, center_px, width_px, height_px):
        cx = self.x_min + (center_px[0] / width_px) * (self.x_max - self.x_min)
        cy = self.y_min + (center_px[1] / height_px) * (self.y_max - self.y_min)
        rx = (self.x_max - self.x_min) * factor
        ry = (self.y_max - self.y_min) * factor
        rel_x = center_px[0] / width_px
        rel_y = center_px[1] / height_px
        self.x_min = cx - rel_x * rx
        self.x_max = cx + (1 - rel_x) * rx
        self.y_min = cy - rel_y * ry
        self.y_max = cy + (1 - rel_y) * ry

    def pan(self, dx_px, dy_px, width_px, height_px):
        # Convert pixel delta to complex delta
        scale_x = (self.x_max - self.x_min) / width_px
        scale_y = (self.y_max - self.y_min) / height_px
        self.x_min -= dx_px * scale_x
        self.x_max -= dx_px * scale_x
        self.y_min -= dy_px * scale_y
        self.y_max -= dy_px * scale_y

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Fractal Explorer - Pan & Independent Zoom")
    clock = pygame.time.Clock()
    
    try:
        font = pygame.font.SysFont("Arial", 14, bold=True)
    except:
        font = None

    m_cam = Camera(-2.1, 0.6, -1.35, 1.35)
    j_cam = Camera(-1.8, 1.8, -1.8, 1.8)

    julia_c = 0 + 0j
    m_surface = pygame.Surface((FRACTAL_SIZE, FRACTAL_SIZE))
    j_surface = pygame.Surface((FRACTAL_SIZE, FRACTAL_SIZE))
    
    m_dirty = True
    j_dirty = True
    
    dragging = False
    drag_start_pos = (0, 0)
    drag_target = None # "m" or "j"

    # Button definitions
    m_reset_rect = pygame.Rect(10, HEIGHT - 35, 80, 25)
    j_reset_rect = pygame.Rect(FRACTAL_SIZE + 10, HEIGHT - 35, 80, 25)

    while True:
        mx, my = pygame.mouse.get_pos()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                # Handle Buttons
                if m_reset_rect.collidepoint(mx, my):
                    m_cam.reset()
                    m_dirty = True
                    continue
                if j_reset_rect.collidepoint(mx, my):
                    j_cam.reset()
                    j_dirty = True
                    continue

                if event.button == 1: # Left click drag (Panning)
                    dragging = True
                    drag_start_pos = (mx, my)
                    drag_target = "m" if mx < FRACTAL_SIZE else "j"
                
                elif event.button == 4: # Zoom In
                    if mx < FRACTAL_SIZE:
                        m_cam.zoom(0.8, (mx, my), FRACTAL_SIZE, FRACTAL_SIZE)
                        m_dirty = True
                    else:
                        j_cam.zoom(0.8, (mx - FRACTAL_SIZE, my), FRACTAL_SIZE, FRACTAL_SIZE)
                        j_dirty = True
                elif event.button == 5: # Zoom Out
                    if mx < FRACTAL_SIZE:
                        m_cam.zoom(1.25, (mx, my), FRACTAL_SIZE, FRACTAL_SIZE)
                        m_dirty = True
                    else:
                        j_cam.zoom(1.25, (mx - FRACTAL_SIZE, my), FRACTAL_SIZE, FRACTAL_SIZE)
                        j_dirty = True

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging = False
                    drag_target = None

            elif event.type == pygame.MOUSEMOTION:
                if dragging:
                    dx, dy = mx - drag_start_pos[0], my - drag_start_pos[1]
                    drag_start_pos = (mx, my)
                    if drag_target == "m":
                        m_cam.pan(dx, dy, FRACTAL_SIZE, FRACTAL_SIZE)
                        m_dirty = True
                    elif drag_target == "j":
                        j_cam.pan(dx, dy, FRACTAL_SIZE, FRACTAL_SIZE)
                        j_dirty = True

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # Update julia_c based on mouse over Mandelbrot ONLY if not dragging or dragging m
        if mx < FRACTAL_SIZE and (not dragging or drag_target == "m"):
            cx = m_cam.x_min + (mx / FRACTAL_SIZE) * (m_cam.x_max - m_cam.x_min)
            cy = m_cam.y_min + (my / FRACTAL_SIZE) * (m_cam.y_max - m_cam.y_min)
            new_c = complex(cx, cy)
            if new_c != julia_c:
                julia_c = new_c
                j_dirty = True

        # Render
        if m_dirty:
            m_iters = compute_mandelbrot_numba(m_cam.x_min, m_cam.x_max, m_cam.y_min, m_cam.y_max, FRACTAL_SIZE, FRACTAL_SIZE, MAX_ITER)
            m_rgb = apply_palette_numba(m_iters, PALETTE, MAX_ITER)
            pygame.surfarray.blit_array(m_surface, m_rgb)
            m_dirty = False
            
        if j_dirty:
            j_iters = compute_julia_numba(julia_c.real, julia_c.imag, j_cam.x_min, j_cam.x_max, j_cam.y_min, j_cam.y_max, FRACTAL_SIZE, FRACTAL_SIZE, MAX_ITER)
            j_rgb = apply_palette_numba(j_iters, PALETTE, MAX_ITER)
            pygame.surfarray.blit_array(j_surface, j_rgb)
            j_dirty = False

        # Draw
        screen.blit(m_surface, (0, 0))
        screen.blit(j_surface, (FRACTAL_SIZE, 0))
        
        # UI overlays
        if font:
            # Info bars
            pygame.draw.rect(screen, (0, 0, 0, 160), (10, 10, 220, 20))
            pygame.draw.rect(screen, (0, 0, 0, 160), (FRACTAL_SIZE + 10, 10, 320, 20))
            screen.blit(font.render("Mandelbrot Explorer [Drag to Pan]", True, (255, 255, 255)), (15, 12))
            screen.blit(font.render(f"Julia c = {julia_c.real:+.4f} {julia_c.imag:+.4f}i", True, (255, 200, 100)), (FRACTAL_SIZE + 15, 12))
            
            # Reset buttons
            for rect, is_m in [(m_reset_rect, True), (j_reset_rect, False)]:
                color = (70, 70, 70) if not rect.collidepoint(mx, my) else (100, 100, 120)
                pygame.draw.rect(screen, color, rect, border_radius=3)
                pygame.draw.rect(screen, (150, 150, 150), rect, 1, border_radius=3)
                btn_text = font.render(f"Reset {'M' if is_m else 'J'}", True, (255, 255, 255))
                screen.blit(btn_text, btn_text.get_rect(center=rect.center))
            
            # FPS
            fps_text = font.render(f"FPS: {clock.get_fps():.1f}", True, (100, 255, 100))
            screen.blit(fps_text, (WIDTH - 70, HEIGHT - 20))

        pygame.draw.line(screen, (40, 40, 40), (FRACTAL_SIZE, 0), (FRACTAL_SIZE, HEIGHT), 2)
        pygame.display.flip()
        clock.tick(120)

if __name__ == "__main__":
    main()
