// src/kernels/cpu/pool_bufs.hpp - ExpertPool's per-expert buffers, shared by pool.cpp and pool_native.cpp.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::kernels::cpu {

struct ExpertPool::Exl3PoolBuf {
    Exl3Act g_act[MAXT];
    Exl3Act u_act[MAXT];
    Exl3Act d_act[MAXT];
    std::atomic<uint8_t> g_state[MAXT];   // 0 = idle, 1 = prepping, 2 = ready
    std::atomic<uint8_t> u_state[MAXT];
};

struct ExpertPool::Mx8PoolBuf {
    bool gu_ready = false;
    bool d_ready = false;
    size_t gu_stride = 0;
    size_t d_stride = 0;
    std::vector<const void*> uniq_acts;
    std::vector<float> gu_prep;
    std::vector<float> down_prep;
    const float* gu_ptrs[kMaxSplitMulti][MAXT] = {};
    float* down_slot(int e, int t) { return down_prep.data() + ((size_t) e * MAXT + (size_t) t) * d_stride; }
};

struct alignas(64) ExpertPool::FusedBlocks {
    std::atomic<int> blocks_left{0};
    std::atomic<int> rows_left[kNativeMaxFF / kExl3Had];   // gate and up rows
    std::atomic<int> out_left[kExl3MaxN / kExl3Had];       // down rows
};

}  // namespace basalt::kernels::cpu
