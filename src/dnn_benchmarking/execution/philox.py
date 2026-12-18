import numpy as np


TABLE_SIZE = 1 << 16
INPUT_FILL_PREFIX = "dnn_benchmark_fill"
_MASK = (1 << 32) - 1
_M0, _M1 = 0xD2511F53, 0xCD9E8D57
_W0, _W1 = 0x9E3779B9, 0xBB67AE85


def philox_word(seed: int, uid: int, indices: np.ndarray) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.uint64)
    c0, c1 = indices & _MASK, indices >> 32
    c2, c3 = uid & _MASK, (uid >> 32) & _MASK
    k0, k1 = seed & _MASK, (seed >> 32) & _MASK
    for _ in range(10):
        p0, p1 = c0 * _M0, c2 * _M1
        c0, c1, c2, c3 = (
            (p1 >> 32) ^ c1 ^ k0,
            p1 & _MASK,
            (p0 >> 32) ^ c3 ^ k1,
            p0 & _MASK,
        )
        k0, k1 = (k0 + _W0) & _MASK, (k1 + _W1) & _MASK
    return c0.astype(np.uint32)


DEVICE_SOURCE = f"""
using u64 = unsigned long long;
using u32 = unsigned int;

__device__ u32 philox_word(u64 seed, u64 uid, u64 index) {{
    u32 c0 = index, c1 = index >> 32, c2 = uid, c3 = uid >> 32;
    u32 k0 = seed, k1 = seed >> 32;
    for (int r = 0; r < 10; ++r) {{
        u64 p0 = u64(c0) * {_M0}u, p1 = u64(c2) * {_M1}u;
        c0 = u32(p1 >> 32) ^ c1 ^ k0;
        c1 = u32(p1);
        c2 = u32(p0 >> 32) ^ c3 ^ k1;
        c3 = u32(p0);
        k0 += {_W0}u;
        k1 += {_W1}u;
    }}
    return c0;
}}

template <class Word>
__device__ void fill(Word* dst, const Word* table, const u64* axes, u32 rank,
                     u64 count, u64 base, u64 seed, u64 uid, u32 mask) {{
    const u64 step = u64(gridDim.x) * blockDim.x;
    for (u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {{
        u64 to = i, from = base + i;
        if (rank) {{
            to = 0;
            from = base;
            u64 rest = i;
            for (u32 axis = 0; axis < rank; ++axis) {{
                u64 extent = axes[3 * axis];
                u64 coord = rest % extent;
                rest /= extent;
                to += coord * axes[3 * axis + 1];
                from += coord * axes[3 * axis + 2];
            }}
        }}
        dst[to] = table[mask ? (philox_word(seed, uid, from) & mask) : 0];
    }}
}}

#define ENTRY(N, Word) \\
extern "C" __global__ void {INPUT_FILL_PREFIX}##N(Word* dst, const Word* table, const u64* axes, \\
    u32 rank, u64 count, u64 base, u64 seed, u64 uid, u32 mask) {{ \\
    fill(dst, table, axes, rank, count, base, seed, uid, mask); \\
}}
ENTRY(1, unsigned char)
ENTRY(2, unsigned short)
ENTRY(4, u32)
ENTRY(8, u64)
""".encode()
