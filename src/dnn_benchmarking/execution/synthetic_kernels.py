# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import prod


OPERATIONS = ("conv", "matmul", "sdpa", "norm", "batchnorm")
SIZES = ("small", "large")


def parse_filter(text: str, choices: tuple[str, ...]) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(","))
    if any(value not in choices for value in values):
        raise ValueError("must contain only: " + ", ".join(choices))
    return values


@dataclass(frozen=True)
class KernelSpec:
    op: str
    size: str
    shape: tuple[int, ...]
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    buffers: tuple[int, ...]
    flops: int

    @property
    def graph_id(self) -> str:
        return f"synthetic:{self.op}:{self.size}"

    @property
    def graph_name(self) -> str:
        return f"synthetic_{self.op}_{self.size}"

    @property
    def kernel_name(self) -> str:
        return f"{self.graph_name}_fp32"

    @property
    def io_bytes(self) -> int:
        return 4 * sum(self.buffers)

    def version(self, source: bytes) -> str:
        record = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return sha256(source + b"\0" + record.encode()).hexdigest()[:12]


def _spec(op: str, size: str, shape: tuple[int, ...]) -> KernelSpec:
    if op == "conv":
        n, h, w, ci, co = shape
        pixels = n * h * w
        grid, block = (w // 8, h // 8, n * co // 16), (256, 1, 1)
        buffers = (pixels * ci, 9 * ci * co, pixels * co)
        flops = 18 * pixels * ci * co
    elif op == "matmul":
        m, n, k = shape
        grid, block = (n // 32, m // 32, 1), (16, 16, 1)
        buffers, flops = (m * k, k * n, m * n), 2 * m * n * k
    elif op == "sdpa":
        heads, seq, d = shape
        grid, block = (seq // 8, heads, 1), (128, 1, 1)
        buffers, flops = (heads * seq * d,) * 4, 4 * heads * seq * seq * d
    elif op == "norm":
        rows, hidden = shape
        grid, block = (rows, 1, 1), (256, 1, 1)
        buffers = (rows * hidden, hidden, hidden, rows * hidden)
        flops = rows * (7 * hidden + 5)
    else:
        n, c, h, w = shape
        elements = n * c * h * w
        grid, block = (elements // 1024, 1, 1), (256, 1, 1)
        buffers = (elements, c, c, c, c, elements)
        flops = 4 * elements
    return KernelSpec(op, size, shape, grid, block, buffers, flops)


_SHAPES = (
    ("conv", (2, 32, 32, 16, 32), (4, 128, 128, 64, 64)),
    ("matmul", (384, 384, 384), (1536, 1536, 1536)),
    ("sdpa", (8, 128, 32), (16, 1024, 32)),
    ("norm", (1024, 512), (65536, 1024)),
    ("batchnorm", (16, 64, 32, 32), (320, 128, 32, 32)),
)
CATALOG = tuple(
    _spec(op, size, shape)
    for op, *shapes in _SHAPES
    for size, shape in zip(SIZES, shapes)
)


def select_specs(ops=(), sizes=()) -> tuple[KernelSpec, ...]:
    return tuple(
        s
        for s in CATALOG
        if (not ops or s.op in ops) and (not sizes or s.size in sizes)
    )


_SOURCE = r"""
#ifdef __HIP_PLATFORM_AMD__
#define XOR_SHFL(v, mask, width) __shfl_xor(v, mask, width)
#else
#define XOR_SHFL(v, mask, width) __shfl_xor_sync(0xffffffffu, v, mask, width)
#endif

extern "C" __global__ void synthetic_fill(float* p, int n, unsigned seed, int low, int high) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        unsigned v = (unsigned)i + seed * 0x9e3779b9u;
        v = (v ^ (v >> 16)) * 0x7feb352du;
        v = (v ^ (v >> 15)) * 0x846ca68bu;
        v ^= v >> 16;
        float value = ((int)(v & 65535u) - 32768) * (1.0f / 32768.0f);
        p[i] = i >= low && i < high ? 1.0f + value * 0.5f : value;
    }
}

extern "C" __global__ void synthetic_sweep(const unsigned* p, int n, unsigned* sink) {
    unsigned sum = 0;
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = id; i < n; i += blockDim.x * gridDim.x)
        sum += p[i];
    sink[id] = sum;
}

#ifdef __HIP_PLATFORM_AMD__
extern "C" __global__ void synthetic_gate(unsigned* words, unsigned long long ticks) {
    unsigned long long start = wall_clock64();
    while (__hip_atomic_load(words, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
        if (wall_clock64() - start >= ticks) {
            __hip_atomic_store(words + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}
#endif

template<int H, int W, int CI, int CO>
__device__ void conv(const float* x, const float* f, float* y) {
    __shared__ float tile[100 * 8];
    __shared__ float weights[72 * 16];
    int t = threadIdx.x;
    int group = blockIdx.z % (CO / 16), batch = blockIdx.z / (CO / 16);
    int py = (t / 4) / 8, px = (t / 4) % 8, lane = t % 4;
    int row = blockIdx.y * 8, col = blockIdx.x * 8, oc = group * 16 + lane;
    float acc[4] = {};
    for (int ch = 0; ch < CI; ch += 8) {
        for (int i = t; i < 800; i += 256) {
            int iy = row + i / 80 - 1, ix = col + (i / 8) % 10 - 1;
            tile[i] = iy >= 0 && iy < H && ix >= 0 && ix < W
                ? x[((batch * H + iy) * W + ix) * CI + ch + i % 8] : 0.0f;
        }
        for (int i = t; i < 1152; i += 256)
            weights[i] = f[((i / 128) * CI + ch + (i / 16) % 8) * CO + group * 16 + i % 16];
        __syncthreads();
        for (int ky = 0; ky < 3; ++ky)
            for (int kx = 0; kx < 3; ++kx)
                for (int c = 0; c < 8; ++c) {
                    float a = tile[((py + ky) * 10 + px + kx) * 8 + c];
                    for (int j = 0; j < 4; ++j)
                        acc[j] = fmaf(a, weights[((ky * 3 + kx) * 8 + c) * 16 + lane + j * 4], acc[j]);
                }
        __syncthreads();
    }
    for (int j = 0; j < 4; ++j)
        y[((batch * H + row + py) * W + col + px) * CO + oc + j * 4] = acc[j];
}

template<int M, int N, int K>
__device__ void matmul(const float* a, const float* b, float* c) {
    __shared__ float at[32][33], bt[32][32];
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * 32 + y, col = blockIdx.x * 32 + x;
    float c00 = 0, c01 = 0, c10 = 0, c11 = 0;
    for (int k = 0; k < K; k += 32) {
        for (int dy = 0; dy < 32; dy += 16)
            for (int dx = 0; dx < 32; dx += 16) {
                at[y + dy][x + dx] = a[(row + dy) * K + k + x + dx];
                bt[y + dy][x + dx] = b[(k + y + dy) * N + col + dx];
            }
        __syncthreads();
        for (int i = 0; i < 32; ++i) {
            float a0 = at[y][i], a1 = at[y + 16][i];
            float b0 = bt[i][x], b1 = bt[i][x + 16];
            c00 = fmaf(a0, b0, c00); c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10); c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }
    c[row * N + col] = c00; c[row * N + col + 16] = c01;
    c[(row + 16) * N + col] = c10; c[(row + 16) * N + col + 16] = c11;
}

template<int S, int D>
__device__ void sdpa(const float* q, const float* k, const float* v, float* o) {
    __shared__ float qt[8][D], kt[D][17], vt[16][D];
    volatile __shared__ float probs[8][16];
    int t = threadIdx.x, row = t / 16, lane = t % 16;
    int offset = blockIdx.y * S * D, query = (blockIdx.x * 8 + row) * D + offset;
    qt[row][lane] = q[query + lane];
    qt[row][lane + 16] = q[query + lane + 16];
    float max_score = -3.402823466e+38f, normalizer = 0, out0 = 0, out1 = 0;
    for (int base = 0; base < S; base += 16) {
        for (int i = t; i < 16 * D; i += 128) {
            kt[i % D][i / D] = k[offset + base * D + i];
            vt[i / D][i % D] = v[offset + base * D + i];
        }
        __syncthreads();
        float score = 0;
        for (int d = 0; d < D; ++d)
            score = fmaf(qt[row][d], kt[d][lane], score);
        score *= rsqrtf((float)D);
        float next = score;
        for (int mask = 8; mask; mask /= 2)
            next = fmaxf(next, XOR_SHFL(next, mask, 16));
        next = fmaxf(max_score, next);
        float rescale = expf(max_score - next);
        float weight = expf(score - next), sum = weight;
        for (int mask = 8; mask; mask /= 2)
            sum += XOR_SHFL(sum, mask, 16);
        normalizer = fmaf(rescale, normalizer, sum);
        max_score = next;
        probs[row][lane] = weight;
        __syncthreads();
        out0 *= rescale; out1 *= rescale;
        for (int i = 0; i < 16; ++i) {
            float p = probs[row][i];
            out0 = fmaf(p, vt[i][lane], out0);
            out1 = fmaf(p, vt[i][lane + 16], out1);
        }
        __syncthreads();
    }
    o[query + lane] = out0 / normalizer;
    o[query + lane + 16] = out1 / normalizer;
}

__device__ float sum32(float x) {
    for (int mask = 16; mask; mask /= 2)
        x += XOR_SHFL(x, mask, 32);
    return x;
}

template<int H>
__device__ void norm(const float* x, const float* scale, const float* bias, float* y) {
    __shared__ float sums[8], squares[8], mean, inv_std;
    int t = threadIdx.x, start = blockIdx.x * H;
    float sum = 0, square = 0;
    for (int i = t; i < H; i += 256) {
        float a = x[start + i];
        sum += a;
        square = fmaf(a, a, square);
    }
    sum = sum32(sum); square = sum32(square);
    if (t % 32 == 0) {
        sums[t / 32] = sum;
        squares[t / 32] = square;
    }
    __syncthreads();
    if (t < 32) {
        sum = sum32(t < 8 ? sums[t] : 0.0f);
        square = sum32(t < 8 ? squares[t] : 0.0f);
        if (t == 0) {
            mean = sum / H;
            inv_std = rsqrtf(fmaxf(0.0f, fmaf(-mean, mean, square / H)) + 1.0e-5f);
        }
    }
    __syncthreads();
    for (int i = t; i < H; i += 256)
        y[start + i] = fmaf((x[start + i] - mean) * inv_std, scale[i], bias[i]);
}

template<int C, int HW>
__device__ void batchnorm(const float* x, const float* mean, const float* inv_std,
                          const float* scale, const float* bias, float* y) {
    int base = blockIdx.x * HW, channel = blockIdx.x % C;
    float m = mean[channel], inv = inv_std[channel], s = scale[channel], b = bias[channel];
    for (int i = threadIdx.x; i < HW; i += 256)
        y[base + i] = fmaf((x[base + i] - m) * inv, s, b);
}
"""


def _entrypoint(spec: KernelSpec) -> str:
    shape = spec.shape
    if spec.op in ("conv", "sdpa", "norm"):
        dims = shape[1:]
    elif spec.op == "batchnorm":
        dims = (shape[1], prod(shape[2:]))
    else:
        dims = shape
    args = ", ".join(
        f"{'const ' if i < len(spec.buffers) - 1 else ''}float* p{i}"
        for i in range(len(spec.buffers))
    )
    params = ", ".join(f"p{i}" for i in range(len(spec.buffers)))
    template = ", ".join(map(str, dims))
    return (
        f'extern "C" __global__ void {spec.kernel_name}({args}) {{\n'
        f"    {spec.op}<{template}>({params});\n}}\n"
    )


KERNEL_SOURCE = (_SOURCE + "\n".join(map(_entrypoint, CATALOG))).encode()
SOURCE_SHA12 = sha256(KERNEL_SOURCE).hexdigest()[:12]
