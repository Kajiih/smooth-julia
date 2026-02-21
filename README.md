# Julia Morph - Interactive Fractal Explorer

This project features both a high-performance Python/Pygame explorer and a modern React web application hosted on Vercel.

## Web Version (React + Vite)
The web version uses Web Workers for real-time fractal generation, allowing for smooth, fluid exploration of Julia sets.

### Deployment
To deploy to Vercel:
1. Ensure you have the [Vercel CLI](https://vercel.com/cli) installed.
2. Run `vercel` in this directory.

## Python Version (Pygame + Numba)
The original desktop explorer uses Numba for JIT-accelerated fractal computation.
Run with: `python main.py`
