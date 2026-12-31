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

struct Region {{
    u64 end_block, dst, table, count, base, uid, mask, axes, rank;
}};
static_assert(sizeof(Region) == 9 * sizeof(u64), "fill metadata layout");

template <class Word>
__device__ void fill(const u64* metadata, u32 size, u64 seed) {{
    const auto* regions = reinterpret_cast<const Region*>(metadata);
    const u64 blocks = regions[size - 1].end_block;
    for (u64 block = blockIdx.x; block < blocks; block += gridDim.x) {{
        // Find the first region whose block range ends after this block.
        u32 lo = 0, hi = size - 1;
        while (lo < hi) {{
            u32 mid = lo + (hi - lo) / 2;
            if (block < regions[mid].end_block) hi = mid;
            else lo = mid + 1;
        }}
        const Region& region = regions[lo];
        const u64 first = lo ? regions[lo - 1].end_block : 0;
        const u64 i = (block - first) * blockDim.x + threadIdx.x;
        if (i >= region.count) continue;
        u64 to = i, from = region.base + i;
        if (region.rank) {{
            const u64* axes = metadata + region.axes;
            to = 0;
            from = region.base;
            u64 rest = i;
            for (u32 axis = 0; axis < region.rank; ++axis) {{
                u64 extent = axes[3 * axis];
                u64 coord = rest % extent;
                rest /= extent;
                to += coord * axes[3 * axis + 1];
                from += coord * axes[3 * axis + 2];
            }}
        }}
        auto* dst = reinterpret_cast<Word*>(region.dst);
        const auto* table = reinterpret_cast<const Word*>(region.table);
        u32 mask = region.mask;
        dst[to] = table[mask ? (philox_word(seed, region.uid, from) & mask) : 0];
    }}
}}

#define ENTRY(N, Word) \\
extern "C" __global__ void {INPUT_FILL_PREFIX}##N(const u64* metadata, u32 size, u64 seed) {{ \\
    fill<Word>(metadata, size, seed); \\
}}
ENTRY(1, unsigned char)
ENTRY(2, unsigned short)
ENTRY(4, u32)
ENTRY(8, u64)
""".encode()
