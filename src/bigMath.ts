// bigMath.ts
// Arbitrary precision fixed-point math using BigInt

export type BigFixed = bigint;

// Precision: numbers of bits for the fractional part
export const PRECISION = 160n;
export const ONE = 1n << PRECISION;
export const FOUR = 4n << PRECISION;

export function toBig(n: number): BigFixed {
    return BigInt(Math.floor(n * Number(ONE)));
}

export function fromBig(n: BigFixed): number {
    return Number(n) / Number(ONE);
}

export function mul(a: BigFixed, b: BigFixed): BigFixed {
    return (a * b) >> PRECISION;
}

export function add(a: BigFixed, b: BigFixed): BigFixed {
    return a + b;
}

export function sub(a: BigFixed, b: BigFixed): BigFixed {
    return a - b;
}

export function div(a: BigFixed, b: BigFixed): BigFixed {
    return (a << PRECISION) / b;
}
