// worker.ts
import { PRECISION, ONE, FOUR, mul, add, sub, toBig } from './bigMath';

self.onmessage = (e: MessageEvent) => {
  const { 
    type, 
    width, 
    height, 
    maxIter, 
    palette,
    // For BigInt mode
    xMinB, xMaxB, yMinB, yMaxB,
    crB, ciB,
    useBigInt
  } = e.data;

  const data = new Uint8ClampedArray(width * height * 4);
  const paletteArr = new Uint8Array(palette);
  const numColors = paletteArr.length / 3;

  if (useBigInt) {
    const dx = (BigInt(xMaxB) - BigInt(xMinB)) / BigInt(width);
    const dy = (BigInt(yMaxB) - BigInt(yMinB)) / BigInt(height);

    const xMinBig = BigInt(xMinB);
    const yMinBig = BigInt(yMinB);
    const crBig = BigInt(crB || 0);
    const ciBig = BigInt(ciB || 0);

    for (let j = 0; j < height; j++) {
      const cy = yMinBig + BigInt(j) * dy;
      const rowOffset = j * width * 4;
      for (let i = 0; i < width; i++) {
        const cx = xMinBig + BigInt(i) * dx;
        
        let zx = type === 'mandelbrot' ? 0n : cx;
        let zy = type === 'mandelbrot' ? 0n : cy;
        const kx = type === 'mandelbrot' ? cx : crBig;
        const ky = type === 'mandelbrot' ? cy : ciBig;

        let n = 0;
        while (n < maxIter) {
          const zx2 = mul(zx, zx);
          const zy2 = mul(zy, zy);
          if (zx2 + zy2 > FOUR) break;
          
          const zxNext = sub(zx2, zy2) + kx;
          zy = mul(zx << 1n, zy) + ky;
          zx = zxNext;
          n++;
        }

        const pixelIdx = rowOffset + i * 4;
        applyColor(data, pixelIdx, n, maxIter, paletteArr, numColors);
      }
    }
  } else {
    // Current Float mode (fallback/shallow)
    const { xMin, xMax, yMin, yMax, cr, ci } = e.data;
    const dx = (xMax - xMin) / width;
    const dy = (yMax - yMin) / height;

    for (let j = 0; j < height; j++) {
      const cy = yMin + j * dy;
      const rowOffset = j * width * 4;
      for (let i = 0; i < width; i++) {
        const cx = xMin + i * dx;
        let zx = type === 'mandelbrot' ? 0 : cx;
        let zy = type === 'mandelbrot' ? 0 : cy;
        const kx = type === 'mandelbrot' ? cx : cr;
        const ky = type === 'mandelbrot' ? cy : ci;

        let n = 0;
        while (zx * zx + zy * zy <= 4 && n < maxIter) {
          const zx2 = zx * zx;
          const zy2 = zy * zy;
          const zxNew = zx2 - zy2 + kx;
          zy = 2 * zx * zy + ky;
          zx = zxNew;
          n++;
        }
        
        const pixelIdx = rowOffset + i * 4;
        applyColor(data, pixelIdx, n, maxIter, paletteArr, numColors);
      }
    }
  }

  (self as unknown as Worker).postMessage({ buffer: data.buffer, id: e.data.id }, [data.buffer]);
};

function applyColor(data: Uint8ClampedArray, idx: number, n: number, maxIter: number, paletteArr: Uint8Array, numColors: number) {
  if (n === maxIter) {
    data[idx] = 0;
    data[idx + 1] = 0;
    data[idx + 2] = 0;
    data[idx + 3] = 255;
  } else {
    const t = n / maxIter;
    const val = t * (numColors - 1);
    const idx1 = Math.floor(val);
    const idx2 = Math.min(idx1 + 1, numColors - 1);
    const frac = val - idx1;
    const c1Idx = idx1 * 3;
    const c2Idx = idx2 * 3;
    
    data[idx] = paletteArr[c1Idx] + (paletteArr[c2Idx] - paletteArr[c1Idx]) * frac;
    data[idx + 1] = paletteArr[c1Idx + 1] + (paletteArr[c2Idx + 1] - paletteArr[c1Idx + 1]) * frac;
    data[idx + 2] = paletteArr[c1Idx + 2] + (paletteArr[c2Idx + 2] - paletteArr[c1Idx + 2]) * frac;
    data[idx + 3] = 255;
  }
}
