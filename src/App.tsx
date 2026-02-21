import React, { useEffect, useRef, useState, useCallback, useMemo } from 'react';
import { Maximize2, RotateCcw, Zap, Settings2, Sliders, Palette as PaletteIcon, ChevronRight, ChevronLeft, Layers } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { toBig, PRECISION } from './bigMath';

// --- Worker Pool ---
const WORKER_COUNT = Math.max(navigator.hardwareConcurrency || 4, 4);
const workers: Worker[] = [];
for (let i = 0; i < WORKER_COUNT; i++) {
  workers.push(new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }));
}

// --- SHADERS ---

const VERTEX_SHADER = `
  attribute vec2 position;
  void main() {
    gl_Position = vec4(position, 0.0, 1.0);
  }
`;

const FRAGMENT_SHADER = `
  precision highp float;
  uniform vec2 u_resolution;
  uniform int u_max_iter;
  uniform int u_type; 
  uniform float u_color_speed;
  uniform int u_palette_type;
  uniform int u_use_ds;

  // High and low parts for double-precision emulation
  uniform vec2 u_min_c_hi;
  uniform vec2 u_min_c_lo;
  uniform vec2 u_max_c_hi;
  uniform vec2 u_max_c_lo;
  uniform vec2 u_julia_c_hi;
  uniform vec2 u_julia_c_lo;

  // --- DS Arithmetic (Double-Single) ---
  vec2 ds_set(float a) { return vec2(a, 0.0); }
  
  vec2 ds_add(vec2 a, vec2 b) {
    float s = a.x + b.x;
    float v = s - a.x;
    float l = (a.x - (s - v)) + (b.x - v);
    float r = s + (l + a.y + b.y);
    return vec2(r, (s - r) + (l + a.y + b.y));
  }

  vec2 ds_sub(vec2 a, vec2 b) {
    float s = a.x - b.x;
    float v = s - a.x;
    float l = (a.x - (s - v)) + (-b.x - v);
    float r = s + (l + a.y - b.y);
    return vec2(r, (s - r) + (l + a.y - b.y));
  }

  vec2 ds_mul(vec2 a, vec2 b) {
    float hi = a.x * b.x;
    float lo = a.x * b.y + a.y * b.x;
    float s = hi + lo;
    return vec2(s, (hi - s) + lo);
  }

  vec3 get_color(float t) {
    if (t >= 1.0) return vec3(0.0, 0.0, 0.0);
    t = fract(t * u_color_speed);
    if (u_palette_type == 0) {
      vec3 c1 = vec3(0.0, 0.027, 0.392);
      vec3 c2 = vec3(0.125, 0.420, 0.796);
      vec3 c3 = vec3(0.392, 0.784, 1.0);
      vec3 c4 = vec3(0.929, 1.0, 1.0);
      vec3 c5 = vec3(1.0, 0.667, 0.0);
      vec3 c6 = vec3(0.196, 0.078, 0.0);
      float slice = 1.0 / 5.0;
      if (t < slice) return mix(c1, c2, t / slice);
      if (t < 2.0 * slice) return mix(c2, c3, (t - slice) / slice);
      if (t < 3.0 * slice) return mix(c3, c4, (t - 2.0 * slice) / slice);
      if (t < 4.0 * slice) return mix(c4, c5, (t - 3.0 * slice) / slice);
      return mix(c5, c6, (t - 4.0 * slice) / slice);
    } else if (u_palette_type == 1) {
      return 0.5 + 0.5 * cos(3.14159 * 2.0 * (t + vec3(0.0, 0.33, 0.67)));
    } else {
      return mix(vec3(0.0, 0.0, 0.05), vec3(0.0, 1.0, 1.0), t);
    }
  }

  void main() {
    vec2 p = gl_FragCoord.xy / u_resolution;
    float smooth_n = 0.0;

    if (u_use_ds == 1) {
      // Precise path using Double-Single arithmetic
      vec2 dx_ds = ds_sub(vec2(u_max_c_hi.x, u_max_c_lo.x), vec2(u_min_c_hi.x, u_min_c_lo.x));
      vec2 dy_ds = ds_sub(vec2(u_max_c_hi.y, u_max_c_lo.y), vec2(u_min_c_hi.y, u_min_c_lo.y));
      
      vec2 cx = ds_add(vec2(u_min_c_hi.x, u_min_c_lo.x), ds_mul(vec2(p.x, 0.0), dx_ds));
      vec2 cy = ds_add(vec2(u_min_c_hi.y, u_min_c_lo.y), ds_mul(vec2(p.y, 0.0), dy_ds));
      
      vec2 zx = (u_type == 0) ? vec2(0.0) : cx;
      vec2 zy = (u_type == 0) ? vec2(0.0) : cy;
      vec2 kx = (u_type == 0) ? cx : vec2(u_julia_c_hi.x, u_julia_c_lo.x);
      vec2 ky = (u_type == 0) ? cy : vec2(u_julia_c_hi.y, u_julia_c_lo.y);

      // Deep zoom requires more iterations - local limit allows GPU to breathe
      for (int i = 0; i < 10000; i++) {
        if (i >= u_max_iter) break;
        vec2 zx2 = ds_mul(zx, zx);
        vec2 zy2 = ds_mul(zy, zy);
        if (zx2.x + zy2.x > 16.0) {
          float dist = sqrt(zx2.x + zy2.x);
          float nu = log(log(dist)/log(2.0))/log(2.0);
          smooth_n = float(i) + 1.0 - nu;
          break;
        }
        // z = z^2 + k -> (x+iy)^2 + (kx+iky) = x^2 - y^2 + kx + i(2xy + ky)
        vec2 nzx = ds_add(ds_sub(zx2, zy2), kx);
        vec2 nzy = ds_add(ds_mul(ds_mul(zx, zy), vec2(2.0, 0.0)), ky);
        zx = nzx;
        zy = nzy;
      }
    } else {
      // Fast path using standard floats but with precise boundaries
      vec2 c_min = vec2(u_min_c_hi.x + u_min_c_lo.x, u_min_c_hi.y + u_min_c_lo.y);
      vec2 c_max = vec2(u_max_c_hi.x + u_max_c_lo.x, u_max_c_hi.y + u_max_c_lo.y);
      vec2 c = mix(c_min, c_max, p);
      
      vec2 z = (u_type == 0) ? vec2(0.0) : c;
      vec2 constant = (u_type == 0) ? c : vec2(u_julia_c_hi.x + u_julia_c_lo.x, u_julia_c_hi.y + u_julia_c_lo.y);

      for (int i = 0; i < 10000; i++) {
        if (i >= u_max_iter) break;
        float x2 = z.x * z.x;
        float y2 = z.y * z.y;
        if (x2 + y2 > 16.0) {
          float nu = log(log(x2 + y2) / 2.0 / log(2.0)) / log(2.0);
          smooth_n = float(i) + 1.0 - nu;
          break;
        }
        z = vec2(x2 - y2, 2.0 * z.x * z.y) + constant;
      }
    }

    float t = (smooth_n == 0.0) ? 1.0 : smooth_n / float(u_max_iter);
    gl_FragColor = vec4(get_color(t), 1.0);
  }
`;

interface ViewState {
  cx: number;
  cy: number;
  zoom: number;
}

interface Settings {
  maxIter: number;
  colorSpeed: number;
  paletteType: number;
}

const INITIAL_M_VIEW: ViewState = { cx: -0.75, cy: 0, zoom: 0.8 };
const INITIAL_J_VIEW: ViewState = { cx: 0, cy: 0, zoom: 0.8 };

export default function App() {
  const mCanvasRef = useRef<HTMLCanvasElement>(null);
  const jCanvasRef = useRef<HTMLCanvasElement>(null);
  const mContextRef = useRef<{gl: WebGLRenderingContext, program: WebGLProgram, uniforms: any} | null>(null);
  const jContextRef = useRef<{gl: WebGLRenderingContext, program: WebGLProgram, uniforms: any} | null>(null);
  
  const [mView, setMView] = useState<ViewState>(INITIAL_M_VIEW);
  const [jView, setJView] = useState<ViewState>(INITIAL_J_VIEW);
  const [juliaC, setJuliaC] = useState({ r: 0, i: 0 });
  const [settings, setSettings] = useState<Settings>({
    maxIter: 1024,
    colorSpeed: 1.0,
    paletteType: 0
  });
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [useBigIntMode, setUseBigIntMode] = useState(false);
  const [tiles, setTiles] = useState<Record<string, string>>({}); // tileKey -> blobUrl
  const renderQueue = useRef<any[]>([]);
  const activeWorkers = useRef(0);
  const tileRequestCount = useRef(0);

  // Constants
  const TILE_SIZE = 256;
  const GRID_SIZE = 4; // 4x4 grid during stillness

  const mViewRef = useRef(mView);
  const jViewRef = useRef(jView);
  const juliaCRef = useRef(juliaC);
  const settingsRef = useRef(settings);

  // Sync refs to state for UI consistency, but handlers will update refs directly for speed
  useEffect(() => { mViewRef.current = mView; }, [mView]);
  useEffect(() => { jViewRef.current = jView; }, [jView]);
  useEffect(() => { juliaCRef.current = juliaC; }, [juliaC]);
  useEffect(() => { settingsRef.current = settings; }, [settings]);

  const initGL = (canvas: HTMLCanvasElement) => {
    const gl = canvas.getContext('webgl', { antialias: true, premultipliedAlpha: false });
    if (!gl) return null;

    const createShader = (gl: WebGLRenderingContext, type: number, source: string) => {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      return shader;
    };

    const program = gl.createProgram()!;
    gl.attachShader(program, createShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(program, createShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
    gl.linkProgram(program);
    gl.useProgram(program);

    const vertices = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    const posAttrib = gl.getAttribLocation(program, 'position');
    gl.enableVertexAttribArray(posAttrib);
    gl.vertexAttribPointer(posAttrib, 2, gl.FLOAT, false, 0, 0);

    return {
      gl,
      program,
      uniforms: {
        uRes: gl.getUniformLocation(program, 'u_resolution'),
        uMinCHi: gl.getUniformLocation(program, 'u_min_c_hi'),
        uMinCLo: gl.getUniformLocation(program, 'u_min_c_lo'),
        uMaxCHi: gl.getUniformLocation(program, 'u_max_c_hi'),
        uMaxCLo: gl.getUniformLocation(program, 'u_max_c_lo'),
        uMaxIter: gl.getUniformLocation(program, 'u_max_iter'),
        uType: gl.getUniformLocation(program, 'u_type'),
        uJuliaCHi: gl.getUniformLocation(program, 'u_julia_c_hi'),
        uJuliaCLo: gl.getUniformLocation(program, 'u_julia_c_lo'),
        uColorSpeed: gl.getUniformLocation(program, 'u_color_speed'),
        uPaletteType: gl.getUniformLocation(program, 'u_palette_type'),
        uUseDs: gl.getUniformLocation(program, 'u_use_ds'),
      }
    };
  };

  const getBounds = (view: ViewState, w: number, h: number) => {
    const unit = Math.min(w, h);
    const halfW = (w / unit) / (view.zoom * 0.5) / 2;
    const halfH = (h / unit) / (view.zoom * 0.5) / 2;
    return {
      min: [view.cx - halfW, view.cy - halfH],
      max: [view.cx + halfW, view.cy + halfH]
    };
  };

  const splitDouble = (n: number): [number, number] => {
    const hi = Math.fround(n);
    const lo = n - hi;
    return [hi, lo];
  };

  const renderFrame = (ctx: any, type: number, canvas: HTMLCanvasElement) => {
    const { gl, uniforms } = ctx;
    const view = type === 0 ? mViewRef.current : jViewRef.current;
    
    const dpr = (window.devicePixelRatio || 1) * 2; // Supersample for crispness
    const w = Math.round(canvas.clientWidth * dpr);
    const h = Math.round(canvas.clientHeight * dpr);
    
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }

    const bounds = getBounds(view, w, h);
    const useDs = view.zoom > 100.0; // Switch to DS precision very early

    const minCHi = [Math.fround(bounds.min[0]), Math.fround(bounds.min[1])];
    const minCLo = [bounds.min[0] - minCHi[0], bounds.min[1] - minCHi[1]];
    const maxCHi = [Math.fround(bounds.max[0]), Math.fround(bounds.max[1])];
    const maxCLo = [bounds.max[0] - maxCHi[0], bounds.max[1] - maxCHi[1]];
    
    const jCHi = [Math.fround(juliaCRef.current.r), Math.fround(juliaCRef.current.i)];
    const jCLo = [juliaCRef.current.r - jCHi[0], juliaCRef.current.i - jCHi[1]];

    gl.useProgram(ctx.program);
    gl.uniform2f(uniforms.uRes, w, h);
    gl.uniform2f(uniforms.uMinCHi, minCHi[0], minCHi[1]);
    gl.uniform2f(uniforms.uMinCLo, minCLo[0], minCLo[1]);
    gl.uniform2f(uniforms.uMaxCHi, maxCHi[0], maxCHi[1]);
    gl.uniform2f(uniforms.uMaxCLo, maxCLo[0], maxCLo[1]);
    gl.uniform1i(uniforms.uMaxIter, settingsRef.current.maxIter);
    gl.uniform1i(uniforms.uType, type);
    gl.uniform2f(uniforms.uJuliaCHi, jCHi[0], jCHi[1]);
    gl.uniform2f(uniforms.uJuliaCLo, jCLo[0], jCLo[1]);
    gl.uniform1f(uniforms.uColorSpeed, settingsRef.current.colorSpeed);
    gl.uniform1i(uniforms.uPaletteType, settingsRef.current.paletteType);
    gl.uniform1i(uniforms.uUseDs, useDs ? 1 : 0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };

  useEffect(() => {
    if (mCanvasRef.current && !mContextRef.current) mContextRef.current = initGL(mCanvasRef.current);
    if (jCanvasRef.current && !jContextRef.current) jContextRef.current = initGL(jCanvasRef.current);
    
    let rafId: number;
    const loop = () => {
      // Always render WebGL for interactive feedback
      if (mContextRef.current && mCanvasRef.current) renderFrame(mContextRef.current, 0, mCanvasRef.current);
      if (jContextRef.current && jCanvasRef.current) renderFrame(jContextRef.current, 1, jCanvasRef.current);
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // --- BigInt Tiling System ---
  
  const getPaletteBuffer = useCallback(() => {
    // Current palette for worker (Ionized Blue)
    const colors = [[0, 7, 100], [32, 107, 203], [100, 200, 255], [237, 255, 255], [255, 170, 0], [50, 20, 0]];
    const buf = new Uint8Array(colors.length * 3);
    colors.forEach((c, i) => {
      buf[i*3] = c[0]; buf[i*3+1] = c[1]; buf[i*3+2] = c[2];
    });
    return buf.buffer;
  }, []);

  const renderTile = (tileX: number, tileY: number, view: ViewState, type: 'mandelbrot' | 'julia') => {
    const worker = workers[activeWorkers.current % WORKER_COUNT];
    activeWorkers.current++;
    
    const id = `${tileX}-${tileY}`;
    const dpr = window.devicePixelRatio || 1;
    const canvas = type === 'mandelbrot' ? mCanvasRef.current : jCanvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    const unit = Math.min(rect.width, rect.height);
    const bounds = getBounds(view, rect.width, rect.height);
    
    const dx = (bounds.max[0] - bounds.min[0]) / rect.width;
    const dy = (bounds.max[1] - bounds.min[1]) / rect.height;

    const tileWidth = rect.width / GRID_SIZE;
    const tileHeight = rect.height / GRID_SIZE;

    const xMin = bounds.min[0] + tileX * tileWidth * dx;
    const xMax = bounds.min[0] + (tileX+1) * tileWidth * dx;
    const yMin = bounds.min[1] + tileY * tileHeight * dy;
    const yMax = bounds.min[1] + (tileY+1) * tileHeight * dy;

    worker.onmessage = (e) => {
      activeWorkers.current--;
      const { buffer, id: responseId } = e.data;
      const blob = new Blob([new Uint8Array(buffer)], { type: 'image/png' });
      const url = URL.createObjectURL(blob);
      
      const canvasTmp = document.createElement('canvas');
      canvasTmp.width = TILE_SIZE;
      canvasTmp.height = TILE_SIZE;
      const ctx = canvasTmp.getContext('2d')!;
      const imageData = new ImageData(new Uint8ClampedArray(buffer), TILE_SIZE, TILE_SIZE);
      ctx.putImageData(imageData, 0, 0);
      
      setTiles(prev => ({ ...prev, [responseId]: canvasTmp.toDataURL() }));
      processQueue();
    };

    worker.postMessage({
      id,
      type,
      width: TILE_SIZE,
      height: TILE_SIZE,
      maxIter: settingsRef.current.maxIter,
      palette: getPaletteBuffer(),
      useBigInt: true,
      xMinB: toBig(xMin).toString(),
      xMaxB: toBig(xMax).toString(),
      yMinB: toBig(yMin).toString(),
      yMaxB: toBig(yMax).toString(),
      crB: toBig(juliaCRef.current.r).toString(),
      ciB: toBig(juliaCRef.current.i).toString()
    });
  };

  const processQueue = () => {
    if (renderQueue.current.length > 0 && activeWorkers.current < WORKER_COUNT) {
      const task = renderQueue.current.shift();
      renderTile(task.x, task.y, task.view, task.type);
    }
  };

  const [needsTileReset, setNeedsTileReset] = useState(0);

  useEffect(() => {
    // Determine if we need BigInt (deeper than 10^5)
    // We trigger it for the set the user is interacting with
    const activeZoom = Math.max(mView.zoom, jView.zoom);
    const needsBig = activeZoom > 1e6;
    setUseBigIntMode(needsBig);

    if (needsBig) {
      setTiles({});
      renderQueue.current = [];
      
      const views = [
        { v: mView, t: 'mandelbrot' as const, enabled: true },
        { v: jView, t: 'julia' as const, enabled: true }
      ];

      for (const item of views) {
        if (!item.enabled) continue;
        for (let y = 0; y < GRID_SIZE; y++) {
          for (let x = 0; x < GRID_SIZE; x++) {
            renderQueue.current.push({ x, y, view: item.v, type: item.t });
          }
        }
      }
      for (let i = 0; i < WORKER_COUNT; i++) processQueue();
    }
  }, [mView.cx, mView.cy, mView.zoom, jView.cx, jView.cy, jView.zoom, settings.maxIter]);

  // --- Interaction State ---
  const [isRightDragging, setIsRightDragging] = useState<{target: 'm' | 'j', startX: number, startY: number, startView: ViewState} | null>(null);
  const [isLeftDragging, setIsLeftDragging] = useState(false);
  const lastTouchDist = useRef<number | null>(null);
  const lastTouchMid = useRef<{x: number, y: number} | null>(null);

  const getComplexCoord = (e: React.MouseEvent | React.TouchEvent | MouseEvent, canvas: HTMLCanvasElement, view: ViewState) => {
    const rect = canvas.getBoundingClientRect();
    const clientX = 'touches' in (e as any) ? (e as any).touches[0].clientX : (e as MouseEvent).clientX;
    const clientY = 'touches' in (e as any) ? (e as any).touches[0].clientY : (e as MouseEvent).clientY;
    
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const unit = Math.min(rect.width, rect.height);
    const cr = view.cx + (x - rect.width/2) / (unit * view.zoom * 0.5);
    const ci = view.cy - (y - rect.height/2) / (unit * view.zoom * 0.5);
    return { r: cr, i: -ci };
  };

  const handleMouseDown = (e: React.MouseEvent, target: 'm' | 'j') => {
    const canvas = target === 'm' ? mCanvasRef.current : jCanvasRef.current;
    if (!canvas) return;

    if (e.button === 0 && target === 'm') {
      setIsLeftDragging(true);
      const c = getComplexCoord(e, canvas, mViewRef.current);
      juliaCRef.current = c;
      setJuliaC(c);
    } else if (e.button === 2) {
      setIsRightDragging({
        target,
        startX: e.clientX,
        startY: e.clientY,
        startView: target === 'm' ? mViewRef.current : jViewRef.current
      });
    }
  };

  const handleMouseMoveGlobal = useCallback((e: MouseEvent) => {
    if (isLeftDragging && mCanvasRef.current) {
      const c = getComplexCoord(e, mCanvasRef.current, mViewRef.current);
      juliaCRef.current = c;
      setJuliaC(c);
    }

    if (isRightDragging) {
      const dx = e.clientX - isRightDragging.startX;
      const dy = e.clientY - isRightDragging.startY;
      const canvas = isRightDragging.target === 'm' ? mCanvasRef.current : jCanvasRef.current;
      
      if (canvas) {
        const unit = Math.min(canvas.clientWidth, canvas.clientHeight);
        const scale = 1 / (unit * isRightDragging.startView.zoom * 0.5);
        const nextView = {
          ...isRightDragging.startView,
          cx: isRightDragging.startView.cx - dx * scale,
          cy: isRightDragging.startView.cy + dy * scale
        };
        if (isRightDragging.target === 'm') {
          mViewRef.current = nextView;
          setMView(nextView);
        } else {
          jViewRef.current = nextView;
          setJView(nextView);
        }
      }
    }
  }, [isLeftDragging, isRightDragging]);

  const handleMouseUpGlobal = useCallback(() => {
    setIsLeftDragging(false);
    setIsRightDragging(null);
  }, []);

  useEffect(() => {
    window.addEventListener('mousemove', handleMouseMoveGlobal);
    window.addEventListener('mouseup', handleMouseUpGlobal);
    return () => {
      window.removeEventListener('mousemove', handleMouseMoveGlobal);
      window.removeEventListener('mouseup', handleMouseUpGlobal);
    };
  }, [handleMouseMoveGlobal, handleMouseUpGlobal]);

  // --- Touch & Zoom ---
  const handleTouchMove = (e: React.TouchEvent, target: 'm' | 'j') => {
    if (e.touches.length === 2) {
      const midX = (e.touches[0].clientX + e.touches[1].clientX) / 2;
      const midY = (e.touches[0].clientY + e.touches[1].clientY) / 2;
      const dist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
      
      const canvas = target === 'm' ? mCanvasRef.current : jCanvasRef.current;
      const viewRef = target === 'm' ? mViewRef : jViewRef;
      const setView = target === 'm' ? setMView : setJView;

      if (lastTouchDist.current !== null && lastTouchMid.current !== null && canvas) {
        const factor = dist / lastTouchDist.current;
        const rect = canvas.getBoundingClientRect();
        const unit = Math.min(canvas.clientWidth, canvas.clientHeight);
        
        // Displacement since last frame
        const dMouseX = midX - lastTouchMid.current.x;
        const dMouseY = midY - lastTouchMid.current.y;

        const v = viewRef.current;
        // 1. Handle Panning (displacement of midpoint)
        const scaleCurrent = 1 / (unit * v.zoom * 0.5);
        let newCx = v.cx - dMouseX * scaleCurrent;
        let newCy = v.cy + dMouseY * scaleCurrent;

        // 2. Handle Zoom (at the midpoint)
        const localMidX = midX - rect.left;
        const localMidY = midY - rect.top;

        // Complex coordinate at midpoint before zoom factor
        const midR = newCx + (localMidX - rect.width/2) * scaleCurrent;
        const midI = newCy - (localMidY - rect.height/2) * scaleCurrent;

        const newZoom = v.zoom * factor;
        const scaleNew = 1 / (unit * newZoom * 0.5);
        const nextView = {
          ...v,
          zoom: newZoom,
          cx: midR - (localMidX - rect.width/2) * scaleNew,
          cy: midI + (localMidY - rect.height/2) * scaleNew
        };
        viewRef.current = nextView;
        setView(nextView);
      }
      
      lastTouchDist.current = dist;
      lastTouchMid.current = { x: midX, y: midY };
    } else if (e.touches.length === 1 && target === 'm') {
      const c = getComplexCoord(e, mCanvasRef.current!, mViewRef.current);
      juliaCRef.current = c;
      setJuliaC(c);
    }
  };

  const handleWheel = (e: React.WheelEvent | WheelEvent, target: 'm' | 'j') => {
    (e as any).preventDefault();
    const setView = target === 'm' ? setMView : setJView;
    const viewRef = target === 'm' ? mViewRef : jViewRef;
    const canvas = target === 'm' ? mCanvasRef.current : jCanvasRef.current;
    if (!canvas) return;

    const v = viewRef.current;
    const unit = Math.min(canvas.clientWidth, canvas.clientHeight);

    if (e.ctrlKey) {
      // Pinch to zoom (centered at cursor)
      const factor = e.deltaY > 0 ? 0.9 : 1.1;
      const rect = canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      // Current complex coord under mouse
      const scaleCurrent = 1 / (unit * v.zoom * 0.5);
      const mouseR = v.cx + (mouseX - rect.width / 2) * scaleCurrent;
      const mouseI = v.cy - (mouseY - rect.height / 2) * scaleCurrent;

      const newZoom = v.zoom * factor;
      const scaleNew = 1 / (unit * newZoom * 0.5);

      const nextView = {
        ...v,
        zoom: newZoom,
        cx: mouseR - (mouseX - rect.width / 2) * scaleNew,
        cy: mouseI + (mouseY - rect.height / 2) * scaleNew
      };
      viewRef.current = nextView;
      setView(nextView);
    } else {
      // Two-finger swipe or mouse wheel -> Pan
      const scale = 1 / (unit * v.zoom * 0.5);
      const nextView = {
        ...v,
        cx: v.cx + e.deltaX * scale,
        cy: v.cy - e.deltaY * scale
      };
      viewRef.current = nextView;
      setView(nextView);
    }
  };

  // Attach wheel event with passive: false to allow preventDefault
  useEffect(() => {
    const mCanvas = mCanvasRef.current;
    const jCanvas = jCanvasRef.current;

    const onMWheel = (e: WheelEvent) => handleWheel(e as any, 'm');
    const onJWheel = (e: WheelEvent) => handleWheel(e as any, 'j');

    if (mCanvas) mCanvas.addEventListener('wheel', onMWheel, { passive: false });
    if (jCanvas) jCanvas.addEventListener('wheel', onJWheel, { passive: false });

    return () => {
      if (mCanvas) mCanvas.removeEventListener('wheel', onMWheel);
      if (jCanvas) jCanvas.removeEventListener('wheel', onJWheel);
    };
  }, [handleWheel]);

  return (
    <div className="flex h-screen w-screen bg-black overflow-hidden font-outfit text-white">
      {/* Settings Overlay (Floating) */}
      <AnimatePresence>
        {isSidebarOpen && (
          <motion.div 
            initial={{ x: -320, opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            exit={{ x: -320, opacity: 0 }}
            className="absolute top-6 left-6 bottom-6 w-84 bg-[#0a0a0a] border border-white/10 z-50 flex flex-col p-8 rounded-3xl shadow-[0_30px_100px_rgba(0,0,0,1)] overflow-y-auto"
          >
            <div className="flex items-center justify-between mb-10">
              <div className="flex items-center gap-3">
                <div className="w-2.5 h-7 bg-blue-500 rounded-full shadow-[0_0_15px_rgba(59,130,246,0.5)]" />
                <h2 className="text-xl font-black tracking-tighter">RENDER_MOD_01</h2>
              </div>
              <button 
                onClick={() => setIsSidebarOpen(false)}
                className="p-2 hover:bg-white/10 rounded-xl transition-colors border border-white/5"
                title="Close Settings"
              >
                <ChevronLeft size={20} className="text-gray-400" />
              </button>
            </div>

            <div className="space-y-12">
              {/* Iterations */}
              <div className="space-y-6">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.2em] text-gray-500">
                    <Sliders size={14} className="text-blue-500" />
                    <span>Computation Depth</span>
                  </div>
                  <span className="font-mono text-xs font-bold text-white bg-blue-500/20 px-2 py-0.5 rounded border border-blue-500/30">{settings.maxIter}</span>
                </div>
                <input 
                  type="range" min="32" max="10000" step="32"
                  value={settings.maxIter}
                  onChange={(e) => setSettings({...settings, maxIter: parseInt(e.target.value)})}
                  className="w-full accent-blue-500 bg-white/5 rounded-lg appearance-none h-2 cursor-pointer ring-1 ring-white/10"
                />
                <div className="flex justify-between text-[9px] font-bold text-gray-600 uppercase tracking-widest">
                  <span>Fast</span>
                  <span>Deep_Level</span>
                </div>
              </div>

              {/* Color Speed */}
              <div className="space-y-5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.2em] text-gray-500">
                    <PaletteIcon size={14} />
                    <span>Visual Density</span>
                  </div>
                  <span className="font-mono text-xs font-bold text-emerald-400">x{settings.colorSpeed.toFixed(1)}</span>
                </div>
                <input 
                  type="range" min="0.1" max="5.0" step="0.1"
                  value={settings.colorSpeed}
                  onChange={(e) => setSettings({...settings, colorSpeed: parseFloat(e.target.value)})}
                  className="w-full accent-emerald-500 bg-white/5 rounded-lg appearance-none h-1.5 cursor-pointer ring-1 ring-white/5"
                />
              </div>

              {/* Palette Selection */}
              <div className="space-y-5">
                <div className="text-[10px] font-black uppercase tracking-[0.2em] text-gray-500">Render Pipeline</div>
                <div className="grid grid-cols-1 gap-3">
                  {[
                    { id: 0, name: "Ionized Blue", colors: "from-blue-700 via-blue-400 to-white" },
                    { id: 1, name: "Solar Flare", colors: "from-orange-600 via-red-500 to-yellow-200" },
                    { id: 2, name: "Void Horizon", colors: "from-purple-900 to-cyan-400" }
                  ].map(p => (
                    <button
                      key={p.id}
                      onClick={() => setSettings({...settings, paletteType: p.id})}
                      className={`h-14 w-full rounded-2xl border flex items-center px-5 transition-all group relative overflow-hidden ${
                        settings.paletteType === p.id 
                          ? "bg-white/10 border-blue-500/50" 
                          : "bg-white/5 border-white/5 hover:border-white/10 hover:bg-white/10"
                      }`}
                    >
                      <div className={`w-4 h-4 rounded-full bg-gradient-to-tr mr-4 ${p.colors} shadow-lg`} />
                      <span className={`text-xs font-bold tracking-tight ${settings.paletteType === p.id ? "text-white" : "text-gray-400"}`}>
                        {p.name}
                      </span>
                      {settings.paletteType === p.id && (
                        <div className="absolute inset-y-0 right-0 w-1 bg-blue-500" />
                      )}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="mt-auto pt-10 border-t border-white/5">
              <div className="flex items-center justify-between text-[10px] font-black text-gray-600 uppercase tracking-widest">
                <span>Coordinates</span>
                <span className="text-blue-500/50">Static-Sync</span>
              </div>
              <div className="mt-2 font-mono text-xs font-bold text-gray-400">
                {mView.cx.toFixed(12)}<br/>{mView.cy.toFixed(12)}i
              </div>
              <div className="mt-6 flex items-center justify-between text-[10px] font-black text-gray-600 uppercase tracking-widest">
                <span>Zoom Level</span>
                <span className="text-emerald-500/50">Precise_DS</span>
              </div>
              <div className="mt-2 font-mono text-xs font-bold text-emerald-400">
                10^{Math.log10(mView.zoom).toFixed(2)}
              </div>

              {useBigIntMode && (
                <div className="mt-8 p-4 bg-emerald-500/10 border border-emerald-500/20 rounded-2xl">
                  <div className="flex items-center gap-2 text-emerald-400 font-black text-[10px] uppercase mb-1">
                    <Zap size={14} />
                    <span>Infinite Engine Active</span>
                  </div>
                  <p className="text-[10px] text-gray-500 leading-relaxed font-bold">
                    Precision: {PRECISION.toString()} bits<br/>
                    Tiling: {GRID_SIZE}x{GRID_SIZE} active<br/>
                    Workers: {WORKER_COUNT} cores
                  </p>
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {!isSidebarOpen && (
        <button 
          onClick={() => setIsSidebarOpen(true)}
          className="absolute top-8 left-8 z-50 p-4 bg-black/60 backdrop-blur-xl rounded-2xl border border-white/10 hover:bg-neutral-800 transition-all shadow-[0_10px_30px_rgba(0,0,0,0.5)] group"
        >
          <Settings2 size={24} className="text-gray-400 group-hover:text-white transition-colors" />
        </button>
      )}

      {/* Viewports (Now Stable) */}
      <div 
        className="flex flex-1 gap-[1px] bg-white/5 h-full relative z-10 touch-none overflow-hidden"
        onContextMenu={(e) => e.preventDefault()}
      >
        <div className="relative flex-1 group h-full overflow-hidden">
          <canvas 
            ref={mCanvasRef} 
            className="w-full h-full cursor-crosshair touch-none absolute inset-0" 
            onMouseDown={(e) => handleMouseDown(e, 'm')}
            onTouchStart={() => { 
              lastTouchDist.current = null; 
              lastTouchMid.current = null;
            }}
            onTouchMove={(e) => handleTouchMove(e, 'm')}
          />
          {useBigIntMode && (
            <div className="absolute inset-0 grid grid-cols-4 grid-rows-4 pointer-events-none opacity-90 transition-opacity duration-500">
              {Array.from({ length: 16 }).map((_, i) => {
                const x = i % 4;
                const y = Math.floor(i / 4);
                const key = `m-${x}-${y}`; // Prefix by type
                return (
                  <div key={key} className="relative border border-white/5 bg-black/5">
                    {tiles[key] && <img src={tiles[key]} className="w-full h-full object-cover" />}
                  </div>
                );
              })}
            </div>
          )}
          <div className="absolute bottom-8 right-8 px-4 py-1.5 rounded-full bg-black/40 border border-white/5 text-[9px] font-black uppercase tracking-[0.2em] text-gray-500 backdrop-blur-md">MAP_M01</div>
        </div>
        <div className="relative flex-1 h-full overflow-hidden">
          <canvas 
            ref={jCanvasRef} 
            className="w-full h-full cursor-move touch-none absolute inset-0" 
            onMouseDown={(e) => handleMouseDown(e, 'j')}
            onTouchStart={() => { 
              lastTouchDist.current = null; 
              lastTouchMid.current = null;
            }}
            onTouchMove={(e) => handleTouchMove(e, 'j')}
          />
          {useBigIntMode && (
            <div className="absolute inset-0 grid grid-cols-4 grid-rows-4 pointer-events-none opacity-90 transition-opacity duration-500">
              {Array.from({ length: 16 }).map((_, i) => {
                const x = i % 4;
                const y = Math.floor(i / 4);
                const key = `j-${x}-${y}`; // Prefix by type
                return (
                  <div key={key} className="relative border border-white/5 bg-black/5">
                    {tiles[key] && <img src={tiles[key]} className="w-full h-full object-cover" />}
                  </div>
                );
              })}
            </div>
          )}
          <div className="absolute bottom-8 right-8 px-4 py-1.5 rounded-full bg-black/40 border border-white/5 text-[9px] font-black uppercase tracking-[0.2em] text-gray-500 backdrop-blur-md">SET_J01</div>
        </div>
      </div>

      {/* Floating Controls */}
      <div className="absolute bottom-10 right-10 flex items-center gap-4 p-4 glass-panel bg-black/40 border-white/5 shadow-2xl">
        <button onClick={() => setMView(INITIAL_M_VIEW)} className="p-3 rounded-xl bg-white/5 hover:bg-blue-500/20 transition-all border border-transparent hover:border-blue-500/30 text-gray-400 hover:text-blue-400" title="Reset Mandelbrot">
          <RotateCcw size={20} />
        </button>
        <div className="h-4 w-[1px] bg-white/10" />
        <button onClick={() => setJView(INITIAL_J_VIEW)} className="p-3 rounded-xl bg-white/5 hover:bg-emerald-500/20 transition-all border border-transparent hover:border-emerald-500/30 text-gray-400 hover:text-emerald-400" title="Reset Julia">
          <Maximize2 size={20} />
        </button>
      </div>
    </div>
  );
}
