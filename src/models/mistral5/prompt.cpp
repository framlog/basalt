// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kStageRoom = 32 * kMiB;   // beside the staging's own bytes: its zeroed page and the allocation's granule
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch
constexpr uint64_t kScratchSlack = 16 * kMiB;   // alignment/overhead slack for exact Bump-sized mapped scratch loans
constexpr int kFitProbeInterval = 8;       // successful reads between upward chunk-width probes

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

// The prompt products run on one stream. A router's BF16 rows, the experts' latent planes and a
// dense product's input planes are never live together. Keep disjoint sizes for the tier budget.
size_t input_bytes(const Geometry& g, int64_t rows, bool share) {
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    const size_t dense = mx::act_bytes(rows, wide), latent = mx::act_bytes(rows, g.n_latent);
    const size_t bf = (size_t) rows * g.n_embd * sizeof(uint16_t);
    return share ? std::max({dense, latent, bf}) : dense + latent + bf;
}

std::vector<PeerPingTarget> peer_ping_targets(const core::ExpertTier& tier, const std::vector<char>& direct,
                                              const std::vector<cudaStream_t>& streams) {
    const auto& peers = tier.peers();
    const size_t n = std::min({peers.size(), direct.size(), streams.size()});
    std::vector<PeerPingTarget> out;
    out.reserve(n);
    for (size_t c = 0; c < n; ++c) out.push_back({peers[c]->device(), direct[c] != 0, (void*) streams[c]});
    return out;
}

struct CudaPeerPingOps {
    int ok_code = (int) cudaSuccess;
    int oom_code = (int) cudaErrorMemoryAllocation;
    int get_device(int* dev) const { return (int) cudaGetDevice(dev); }
    int set_device(int dev) const { return (int) cudaSetDevice(dev); }
    int malloc_word(void** ptr) const { return (int) cudaMalloc(ptr, 4); }
    int free_word(void* ptr) const { return (int) cudaFree(ptr); }
    int memset_word(void* ptr, void* st) const { return (int) cudaMemsetAsync(ptr, 1, 4, (cudaStream_t) st); }
    void clear_last_error() const { (void) cudaGetLastError(); }
};

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

struct PromptPath::MicroHost {
    struct Wave {
        int e_off, n, b_off, p_off, pw, ring_half;
    };
    int32_t* ids = nullptr;         // pinned [kMicroMaxRows * k]
    uint64_t* wave_up = nullptr;    // pinned [NE]
    uint64_t* wave_dn = nullptr;    // pinned [NE]
    int32_t* wave_bounds = nullptr; // pinned [2 * NE + 2]
    int32_t* wave_tok = nullptr;    // pinned [kMicroMaxRows * k]
    int32_t* wave_dst = nullptr;    // pinned [kMicroMaxRows * k]
    std::vector<std::vector<int32_t>> pairs_of;
    std::vector<int32_t> on_ids, off_ids;
    std::vector<Wave> waves;

    ~MicroHost() {
        for (void* p : {(void*) ids, (void*) wave_up, (void*) wave_dn, (void*) wave_bounds,
                        (void*) wave_tok, (void*) wave_dst})
            if (p) cudaFreeHost(p);
    }
};

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    free_all();
    mh_.reset();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            if (c < peer_ping_.size() && peer_ping_[c]) {
                cudaFree(peer_ping_[c]);
                peer_ping_[c] = nullptr;
            }
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches with verified peer access, and the other way: its experts are
    // copied card to card in one hop in place of two through the bounce.
    direct_.assign(peers.size(), 0);
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = core::enable_peer_access_pair(m_.device(), peers[c]->device()) &&
                     core::enable_peer_access_pair(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    peer_ping_.clear();
    if (ok) {
        const PeerPingStatus ping_st =
            alloc_peer_ping_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
        if (!ping_st.ok) {
            err = ping_st.err;
            return false;
        }
    }
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    return open_bounce(err);
}

static uint64_t prompt_buffer_bytes(const Geometry& g, int64_t context, int rows, bool share) {
    const int64_t R = rows, P = R * g.n_used;
    uint64_t sum = prompt_work_bytes(g, rows, context, share);
    sum += input_bytes(g, R, share);
    // Keep placement stable by budgeting the optional expert IDs even when the prompt omits them.
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

// Placement budget before sharing buffers (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    return prompt_buffer_bytes(g, context, rows, false);
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return prompt_buffer_bytes(m_.geo(), m_.context(), rows, true); }

static uint64_t prompt_scratch_bytes(const Geometry& g, int64_t context, int rows, bool micro) {
    const auto a256 = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~size_t(255); };
    const int64_t R = rows, P = R * g.n_used;
    bool aliases_inputs = false;
    uint64_t sum = prompt_scratch_work_bytes(g, rows, context, aliases_inputs);
    const int64_t width = std::max<int64_t>(g.n_embd, (int64_t) g.n_head * g.head_dim);
    const size_t half = (size_t) R * g.n_embd * sizeof(uint16_t);
    const bool alias = aliases_inputs && 2 * g.gdp.out_cols() <= g.n_embd && mx::act_bytes(R, width) <= half &&
                       input_bytes(g, R, true) <= 2 * half;
    if (!alias) sum += a256(input_bytes(g, R, true));
    sum += a256(8) + a256(8);
    sum += a256(bk::moe_sort_scratch((int) P, g.n_expert));
    sum += a256((size_t) (g.n_expert + 1) * 4) * 2;
    sum += a256((size_t) P * 4) * 2;
    sum += a256((size_t) g.n_moe * g.n_expert * sizeof(void*)) * 2;
    if (micro) sum += a256((size_t) (2 * g.n_expert + 2) * 4) * 2;
    sum += a256(kBlasWorkspace);
    return sum;
}

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used;
    // When both fit in the loan, put work at the deep end. The first layers have many
    // copies there and we can read them before work starts. On a smaller loan take staging first.
    const size_t bytes = staging_bytes();   // includes a zeroed page past the last blob
    const bool peer_direct = std::any_of(direct_.begin(), direct_.end(), [](char d) { return d != 0; });
    bool ok = true;
    // Peer-to-peer DMA requires cudaMalloc memory: ExpertTier's segmented VMM arena grants access only to the main card.
    // Keep staging out of the loan when direct peer copies are active, falling back to the loan if free VRAM is tight.
    const auto take_staging = [&] {
        if (!peer_direct) return (uint8_t*) bufs_.take(bytes, ok);
        if (!ok) return (uint8_t*) nullptr;
        size_t free_b = 0, total_b = 0;
        const uint64_t floor_b = m_.tier() ? m_.tier()->free_floor() : 0;
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= floor_b && free_b - floor_b >= bytes) {
            bool own_ok = true;
            void* p = core::device_take(bufs_.owned, bytes, own_ok);
            if (own_ok) return (uint8_t*) p;
        }
        const cudaError_t last = cudaPeekAtLastError();
        if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
            ok = false;
            return (uint8_t*) nullptr;
        }
        if (last == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        return (uint8_t*) bufs_.take(bytes, ok);
    };
    const bool deep = stage_n_ > 0 && !peer_direct && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), true);
    if (stage_n_ > 0 && !deep) staging_ = take_staging();
    if (ok) ok = work_layout(*w_, g, rows_, m_.context(), bufs_);
    if (ok && deep) staging_ = take_staging();
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    // Keep the tier budget. Products run in order, so the router can borrow the routed
    // output. Once the experts have been combined, the latent, indexer and key products
    // can use the update if the normalized latent lives separately in xr. The products
    // writing the update use xa beyond the scan output (attention has finished reading xa).
    const int64_t width = std::max<int64_t>(g.n_embd, (int64_t) g.n_head * g.head_dim);
    const size_t half = (size_t) R * g.n_embd * sizeof(uint16_t);
    if (ok && w_->latn == w_->xr && 2 * g.gdp.out_cols() <= g.n_embd && mx::act_bytes(R, width) <= half &&
        input_bytes(g, R, true) <= 2 * half) {
        route_act_ = reinterpret_cast<uint16_t*>(w_->routed);
        act_ = reinterpret_cast<uint16_t*>(w_->upd);
        out_act_ = reinterpret_cast<uint16_t*>(w_->xa) + R * g.n_embd;
    } else {
        route_act_ = act_ = out_act_ = (uint16_t*) a(input_bytes(g, R, true));
    }
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    if (micro_) {
        micro_bounds_d_ = (int32_t*) a((size_t) (2 * g.n_expert + 2) * 4);
        micro_blk_d_ = (int32_t*) a((size_t) (2 * g.n_expert + 2) * 4);
    }
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    if (!staging_) return cudaSuccess;
    const size_t used = 2 * (size_t) stage_n_ * m_.stage_slot();
    return bytes > used ? cudaMemsetAsync(staging_ + used, 0, bytes - used, copy_) : cudaSuccess;
}

void PromptPath::free_all() {
    // No transfer may outlive the scratch it uses, including the initial clear on an error path.
    if (copy_) cudaStreamSynchronize(copy_);
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    bufs_.base = nullptr;
    bufs_.left = 0;
    staging_ = nullptr;
    stage_n_ = 0;
    untouched_ = 0;
    micro_ = false;
    micro_bounds_d_ = nullptr;
    micro_blk_d_ = nullptr;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : pass_streams_[(size_t) s];
    w_->io = tail ? tail_io_ : pass_io_[(size_t) s];
}

bool PromptPath::ping_direct_peers(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || peer_ping_.empty() || direct_.empty() || bounce_.st.empty()) return true;
    const PeerPingStatus st =
        ping_peer_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
    if (!st.ok) {
        err = st.err;
        return false;
    }
    return true;
}

bool PromptPath::open_micro_host(std::string& err) {
    if (mh_) return true;
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, K = g.n_used;
    const size_t max_p = (size_t) kMicroMaxRows * K;
    auto h = std::make_unique<MicroHost>();
    auto pin = [&](auto*& dst, size_t n) {
        if (cudaHostAlloc((void**) &dst, n * sizeof(*dst), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            dst = nullptr;
            return false;
        }
        return true;
    };
    if (!pin(h->ids, max_p) || !pin(h->wave_up, (size_t) NE) || !pin(h->wave_dn, (size_t) NE) ||
        !pin(h->wave_bounds, (size_t) (2 * NE + 2)) || !pin(h->wave_tok, max_p) || !pin(h->wave_dst, max_p)) {
        err = "cannot pin incremental prompt scratch";
        return false;
    }
    h->pairs_of.assign((size_t) NE, {});
    h->on_ids.reserve((size_t) NE);
    h->off_ids.reserve((size_t) NE);
    h->waves.reserve((size_t) NE + 1);
    mh_ = std::move(h);
    return true;
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    if (!ping_direct_peers(err)) return false;
    last_peer_ping_ = std::chrono::steady_clock::now();
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    // Stay on open full-staging buffers if already active for a wide read.
    if (began_ && !micro_) {
        const int full_want = std::min(fit_ ? fit_ : kMaxChunk, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
        if (rows_ >= full_want) return true;
    }
    const int micro_want = std::min(kMicroMaxRows, std::max(64, ((rows + 63) / 64) * 64));
    if (began_ && micro_ && rows <= kMicroMaxRows && rows_ >= micro_want) return true;
    bool want_micro = m_.experts()->off_card() && tier && tier->peers().empty() && rows <= kMicroMaxRows;
    if (want_micro) {
        int off = 0;
        for (int l = 0; l < NL && want_micro; ++l)
            for (int e = 0; e < NE; ++e)
                if (tier->locate(l, e).dev == nullptr) {
                    ++off;
                    if (tier->host_blob(l, e) == nullptr) {
                        want_micro = false;
                        break;
                    }
                }
        want_micro = want_micro && off > 0;
    }
    if (want_micro) {
        if (began_ && !end(st, err)) return false;
        if (!open_micro_host(err)) return false;
        rows_ = micro_want;
        micro_ = true;
        if (!m_.experts()->flush_learn(st, err)) {
            micro_ = false;
            return false;
        }
        tier->settle();
        const auto fallback = [&] {
            free_all();
            if (!restore_tier(st, err)) return false;
            basalt::log::warn("basalt mistral5", "no room for incremental prompt buffers, reading in decode windows");
            windows = true;
            return true;
        };
        const bool use_scratch = tier->partial_lend();
        const uint64_t own = use_scratch ? (prompt_scratch_bytes(g, m_.context(), rows_, true) + kScratchSlack)
                                         : (work_bytes(rows_) + kMargin);
        int ring_slots = kMicroRingSlots;
        uint64_t ring_bytes = 2 * (uint64_t) ring_slots * slot + 4096;
        for (int round = 0;; ++round) {
            const uint64_t need = own + ring_bytes;
            size_t free_b = 0, total_b = 0;
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                micro_ = false;
                err = "cannot query free memory for the incremental prompt path";
                return false;
            }
            free_b += tier->lent_bytes();
            const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
            if (avail >= need) break;
            uint64_t ask_need = need;
            if (use_scratch) (void) tier->plan_lend_bytes(need, 0, ask_need);
            const bool lent = round < 8 && tier->partial_lend() && tier->lend(ask_need, true, use_scratch ? kScratchSlack : kMargin, 0);
            if (tier->tier_failed()) {
                micro_ = false;
                err = "could not move the expert copies for the incremental prompt";
                return false;
            }
            if (!lent && ring_slots > 8) {
                ring_slots = 8;
                ring_bytes = 2 * (uint64_t) ring_slots * slot;
                round = -1;
                continue;
            }
            if (!lent) return fallback();
            tier->settle();
        }
        if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
            micro_ = false;
            return false;
        }
        bufs_.base = tier->lent_data();
        bufs_.left = tier->lent_bytes();
        stage_n_ = ring_slots;
        const cudaError_t status = alloc_all();
        if (status != cudaSuccess) {
            cudaGetLastError();
            if (status == cudaErrorMemoryAllocation) return fallback();
            free_all();
            err = std::string("cannot prepare the incremental prompt buffers: ") + cudaGetErrorString(status);
            return false;
        }
        pass_streams_.assign(1, w_->streams);
        pass_io_.assign(1, w_->io);
        untouched_ = bufs_.left;
        ram_.clear();
        first_pending_ = false;
        began_ = true;
        basalt::log::info("basalt mistral5", "prompt path: incremental micro-ring (%d rows, %d ring slots, lent %.0f MiB)",
                          rows_, stage_n_, (double) tier->lent_bytes() / (double) kMiB);
        return true;
    }
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    // Keep an adaptive chunk cap. After a shortage, probe wider again after a bounded number of successful reads
    // instead of retrying kMaxChunk on every prompt or leaving the cap narrow forever.
    if (!began_) {
        if (fit_ == 0) fit_ = kMaxChunk;
        else if (fit_ < kMaxChunk && fit_reprobe_in_ == 0) {
            fit_ = std::min(kMaxChunk, std::max(kMinChunk, fit_ * 2 / kMinChunk * kMinChunk));
            fit_reprobe_in_ = kFitProbeInterval;
        }
    }
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && !micro_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    micro_ = false;
    rows_ = want;
    const auto narrow_rows = [&] {
        rows_ = fit_ = std::max(kMinChunk, rows_ / 2 / kMinChunk * kMinChunk);
        fit_reprobe_in_ = kFitProbeInterval;
    };
    if (!m_.experts()->flush_learn(st, err)) return false;
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err, boundary_)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // During an external loan the other program can already be using the reserve. Stage one layer at a time
    // and pay for the whole prompt from the remaining copies, counting only segments closed for this prompt.
    boundary_ = m_.vram_loan() ? tier->mapped_base() : -1;
    banks_ = boundary_ >= 0 ? 1 : 2;
    const bool use_scratch = boundary_ < 0 && tier->partial_lend();
    const auto own_of = [&](int r) {
        return use_scratch ? (prompt_scratch_bytes(g, m_.context(), r, false) + kScratchSlack)
                           : (work_bytes(r) + kMargin);
    };
    uint64_t own = own_of(rows_);
    // An external loan unmaps whole segments. Only the ordinary scratch loan can retain displaced copies.
    const int staged_layers = boundary_ >= 0 ? 0 : (tier->peers().empty() ? 4 : 2);
    int most = most_off();
    bool shrunk = false;
    // the full-width chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them) and the
    // stream of the short last piece when the read has one to ride (ride()): that piece is not one of the pass limit's chunks.
    // The piece's stream is sized in steps of kMinChunk like every other buffer, so a kernel that reads the padding of its last
    // tile stays inside it.
    const bool shared = boundary_ < 0 && most > 0;
    int tail_rows = shared && ride_ > 0 ? (ride_ + kMinChunk - 1) / kMinChunk * kMinChunk : 0;
    const auto whole = [&] {   // the chunks of the read that are not its riding piece, at the buffers' present width
        const int rem = rows % rows_;
        return std::max(1, (rows + rows_ - 1) / rows_ - (tail_rows > 0 && rem > 0 && rem <= ride_ ? 1 : 0));
    };
    const int chunks = shared ? std::min(pass_limit(), (rows + rows_ - 1) / rows_) : 1;
    const uint64_t extra_per_row = (chunks - 1) * pass_row_bytes(g);
    uint64_t extra = shared ? ((uint64_t) (std::min(pass_limit(), whole()) - 1) * rows_ + (uint64_t) tail_rows) * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        free_b += tier->lent_bytes();
        const uint64_t avail = boundary_ >= 0 ? (uint64_t) (boundary_ - tier->mapped_base())
                                              : free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        // above the tier's floor, with one block (the loan or the free memory beside it) as large as the staging
        const uint64_t staging = banks_ * (uint64_t) most * slot;
        const uint64_t need = staging_need(own + extra + staging, avail, tier->lent_bytes(), tier->free_floor(),
                                           most > 0 ? staging + kStageRoom : 0);
        if (avail >= need) break;
        // without partial_lend (homes on the card, or non-VMM copies), drop grown ext slots before narrowing the chunk
        if (!shrunk && !tier->partial_lend()) {
            shrunk = true;
            tier->shrink();
            tier->settle();
            most = most_off();
            round = -1;
            continue;
        }
        // Solve the post-lend fixed point in one shot on CPU to avoid multi-round compaction loops.
        const uint64_t short_b = need - avail;
        // The launch margin stays outside the buffers. Keep displaced copies there too,
        // subject to the untouched range after the actual allocations.
        uint64_t ask_need = need;
        uint64_t planned = 0;
        if (use_scratch && tier->plan_lend_bytes(own + extra, (uint64_t) banks_ * slot, planned))
            ask_need = std::max(ask_need, planned);
        const bool lent = round < 8 && tier->partial_lend() &&
                          (boundary_ >= 0 ? tier->lend_bytes(short_b)
                                          : tier->lend(ask_need, true, kScratchSlack, staged_layers));
        if (tier->tier_failed()) {
            err = "could not move the expert copies for the prompt";
            return false;
        }
        if (!lent && tail_rows > 0) {   // the riding piece's stream goes first, and the chunks' streams are asked for as a read without
            tail_rows = 0;              // a rider asks: its first pass is the first of the passes the chunks spread over evenly
            const int total = (rows + rows_ - 1) / rows_, passes = (total + pass_limit() - 1) / pass_limit();
            extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (total + passes - 1) / passes) - 1) * rows_ * pass_row_bytes(g) : 0;
            round = -1;
            continue;
        }
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            // Halving a partial chunk can leave a non-grid width; round down to keep the canonical kMinChunk grid.
            narrow_rows();
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = own_of(rows_);
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            extra = rows_ * extra_per_row;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (boundary_ < 0 && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        // own already reflects the shared layout of the buffers: the other chunks' streams fit beside what the buffers take.
        const uint64_t held = tier->free_floor() + own + banks_ * (uint64_t) most * slot + (uint64_t) tail_rows * pass_row_bytes(g);
        free_b += tier->lent_bytes();
        pass = room_chunks(free_b, held, (uint64_t) rows_ * pass_row_bytes(g), whole(), kMaxPass);
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    bufs_.base = tier->lent_data();
    const uint64_t loan = tier->lent_bytes();
    bufs_.left = loan;
    stage_n_ = most;
    const cudaError_t status = alloc_all();
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) {
            // A wide chunk found no memory (a read right after the start, before the kernel modules took their room): retry
            // with narrower buffers, which lowers the cap for the next read too, rather than reading in decode windows.
            if (boundary_ < 0 && rows_ > kMinChunk) {
                free_all();
                narrow_rows();
                basalt::log::info("basalt mistral5", "prompt path: the buffers did not fit, retrying with chunks of %d rows", rows_);
                return begin(st, rows, windows, err);
            }
            return fallback();
        }
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (tail_rows > 0) {   // the short last chunk's streams, sized to it; none when the card has no room for them
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) tail_rows * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else if (cudaGetLastError() != cudaErrorMemoryAllocation) {
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
    }
    if (pass_slots() > 1) {
        const std::string tail = tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    const uint64_t untouched = bufs_.left;
    untouched_ = untouched;
    int reused = 0, ready = 0;
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0, tail = stage_n_;
        const int occupied = l < banks_ ? 0 : (int) ram_[(size_t) l - banks_].size();
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = tier->lent_copy(l, e, untouched);
                if (dev) ++reused;
            }
            if (!dev) {
                Staged x{0, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->home_card(l, e), x.bk = nb++;
                }
                // Layers 0 and 1 start at the front of each staging half. Store displaced
                // copies for layers 2 and 3 at the back, clear of the first layer in that half.
                const uint8_t* save = nullptr;
                if (l < staged_layers && x.host && tail > occupied) {
                    const uint8_t* src_ptr = tier->lent_copy(l, e, loan);
                    const uintptr_t src_addr = (uintptr_t) src_ptr, begin = (uintptr_t) staging_;
                    // The initial clear has already consumed any slot overlapping staging.
                    if (src_ptr && (src_addr + x.bytes <= begin || src_addr >= begin + staging_bytes())) save = src_ptr;
                }
                x.k = save && l >= banks_ ? --tail : k++;
                uint8_t* to = staging_ + ((size_t) (l % banks_) * stage_n_ + x.k) * slot;
                dev = to;
                if (save) {
                    if (cudaMemcpyAsync(to, save, x.bytes, cudaMemcpyDeviceToDevice, copy_) != cudaSuccess) {
                        free_all();
                        err = "cannot stage a displaced expert";
                        return false;
                    }
                    x.ready = true;
                    ++ready;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    if (ready) {
        basalt::log::info("basalt mistral5", "prompt path: %d first-pass experts staged on the card", ready);
        if (cudaStreamSynchronize(copy_) != cudaSuccess) {
            free_all();
            err = "cannot finish staging displaced experts";
            return false;
        }
    }
    if (reused)
        basalt::log::info("basalt mistral5", "prompt path: reading %d experts from the unused %llu MiB of the loan", reused,
                          (unsigned long long) (untouched >> 20));
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    if (fit_ == kMaxChunk) fit_reprobe_in_ = 0;
    else if (fit_reprobe_in_ > 0) --fit_reprobe_in_;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    const uint64_t untouched = untouched_;
    core::ExpertTier* tier = m_.tier();
    const bool async_restore = tier && tier->main_card_homes() == 0 && !tier->reproducible() && !tier->frozen();
    cudaStreamSynchronize(st);
    free_all();
    return restore_tier(st, err, boundary_, untouched, boundary_ >= 0 ? false : async_restore);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? staging_bytes() : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err, int64_t boundary, uint64_t untouched_prefix,
                              bool async_restore) {
    core::ExpertTier* tier = m_.tier();
    if (boundary >= 0) {
        if (!tier->reclaim_to(boundary, err)) return false;
        if (!m_.experts()->prompt_begin(st, err)) return false;
    } else {
        // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
        bool no_room = false;
        if (!tier->reclaim(err, true, &no_room, untouched_prefix, async_restore)) {
            if (!no_room) return false;
            basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
            err.clear();
        }
        tier->grow_start();
        if (!async_restore && !tier->grow_finish()) {
            err = "mistral5: failed to grow the VRAM expert tier";
            return false;
        }
        if (!m_.experts()->prompt_begin(st, err, /*settle_bulk=*/!async_restore)) return false;
    }
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

bool PromptPath::issue(int l, int rows, std::string& err) {
    if (l == 0 && !peer_ping_.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_peer_ping_ >= std::chrono::milliseconds(1500)) {
            if (!ping_direct_peers(err)) return false;
            last_peer_ping_ = now;
        }
    }
    const int b = l % banks_;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        cudaSetDevice(m_.tier()->peers()[card]->device());
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
        cudaSetDevice(m_.device());
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    for (Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (banks_ == 2 && l == 0 && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
        cudaStreamWaitEvent(copy_, done_[1], 0);
        for (Staged& x : ram_[1]) {
            if (batch_dst_.size() >= (size_t) stage_n_) break;
            if (x.ready || !x.batch) continue;
            queue(1, x);
            x.ready = true;
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card]) continue;
        if (direct_of(card)) {   // one hop: the second card's memory into the staging, on the main card's copy stream
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    cudaEventRecord(copied_[b], copy_);
    return true;
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (micro_) {
        first_pending_ = false;
        return;
    }
    first_pending_ = staging_ && m_.geo().n_moe > 0;
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    // The routed output is an unused FP32 row per token until the experts
    // have been combined. Both BF16 terms fit there in either work layout.
    auto* hi = reinterpret_cast<uint16_t*>(w_->routed);
    bf16_split(x, hi, n, st);
    gemm_xb(lat_down, g.n_latent, E, hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, hi + n, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

void PromptPath::route_bf16(const uint16_t* hi, const uint16_t* lo, int rows, const uint16_t* router, const float* bias,
                            const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                            float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

static void run_w4_experts(const Geometry& g, const unsigned long long* up_blobs, const unsigned long long* dn_blobs,
                           const void* xq_lat, int64_t lat_rows, int n_experts, int64_t pairs,
                           const int32_t* bounds, int32_t* blk, const int32_t* tok, const int32_t* dst,
                           void* xq_h, float* out, bool colmajor_down, bool down_sectors, cudaStream_t st,
                           const float* rw = nullptr) {
    const int LT = g.n_latent, F = g.n_ff_exp;
    mx::plan_blocks_w4(bounds, n_experts, blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = n_experts;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = bounds;
    up.blk_off = blk;
    up.blocks = mx::max_blocks_w4(pairs, n_experts);
    up.ids = tok;
    up.w_mxfp4 = true;
    up.relu2_act = xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = xq_h;
    dn.act_rows = pairs;
    dn.ids = nullptr;
    dn.dst_ids = dst;
    if (rw) {
        dn.dst_tok = tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    bk::moe_sort(ids, rows, g.n_used, g.n_expert, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    if (rw) cudaMemsetAsync(out, 0, (size_t) rows * (size_t) g.n_latent * sizeof(float), st);
    run_w4_experts(g, up_blobs, dn_blobs, xq_lat, lat_rows, g.n_expert, max_pairs, b.bounds, b.blk, b.tok, b.dst,
                   b.xq_h, out, colmajor_down, down_sectors, st, rw);
}

void PromptPath::micro_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, LT = g.n_latent, K = g.n_used, F = g.n_ff_exp;
    const int P = rows * K;
    const uint64_t slot = m_.stage_slot();
    const bool colmajor_dn = tier->sparse_down();
    const bool down_sectors = tier->fmt(l).down_sectors;
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, F);
    bk::native_expert_gateless(L, g.clamp);

    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    cudaMemcpyAsync(mh_->ids, ids, (size_t) P * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 micro prefill: stream sync failed");

    for (int e = 0; e < NE; ++e) mh_->pairs_of[(size_t) e].clear();
    mh_->on_ids.clear();
    mh_->off_ids.clear();
    mh_->waves.clear();

    for (int p = 0; p < P; ++p) {
        const int32_t e = mh_->ids[p];
        if (e < 0 || e >= NE) continue;
        auto& vec = mh_->pairs_of[(size_t) e];
        if (vec.empty()) {
            if (tier->locate(l, e).dev != nullptr) mh_->on_ids.push_back(e);
            else mh_->off_ids.push_back(e);
        }
        vec.push_back(p);
    }
    std::sort(mh_->on_ids.begin(), mh_->on_ids.end());
    std::sort(mh_->off_ids.begin(), mh_->off_ids.end());

    // Pre-pack all waves into disjoint slices of pinned host arrays and upload them once before launching any wave,
    // so the host never overwrites a pinned slice while an earlier cudaMemcpyAsync is still in flight on `st`.
    int e_off = 0, b_off = 0, p_off = 0;
    auto pack_wave = [&](const int32_t* exps, int nw, int ring_half) {
        MicroHost::Wave wv{e_off, nw, b_off, p_off, 0, ring_half};
        int local_p = 0;
        for (int s = 0; s < nw; ++s) {
            const int e = exps[s];
            const uint8_t* dev = ring_half < 0 ? tier->locate(l, e).dev
                                               : (staging_ + ((size_t) ring_half * stage_n_ + (size_t) s) * slot);
            mh_->wave_up[e_off + s] = (uint64_t) dev;
            mh_->wave_dn[e_off + s] = (uint64_t) (dev + L.down_off);
            mh_->wave_bounds[b_off + s] = local_p;
            for (int32_t p : mh_->pairs_of[(size_t) e]) {
                mh_->wave_tok[p_off + local_p] = p / K;
                mh_->wave_dst[p_off + local_p] = p;
                ++local_p;
            }
        }
        mh_->wave_bounds[b_off + nw] = local_p;
        wv.pw = local_p;
        mh_->waves.push_back(wv);
        e_off += nw;
        b_off += nw + 1;
        p_off += local_p;
    };

    if (!mh_->on_ids.empty()) pack_wave(mh_->on_ids.data(), (int) mh_->on_ids.size(), -1);
    if (!mh_->off_ids.empty()) {
        for (int i = 0; i < (int) mh_->off_ids.size(); i += stage_n_) {
            const int nw = std::min(stage_n_, (int) mh_->off_ids.size() - i);
            pack_wave(mh_->off_ids.data() + i, nw, (i / stage_n_) & 1);
        }
    }
    if (e_off == 0) return;

    cudaMemcpyAsync(up_ptrs_, mh_->wave_up, (size_t) e_off * sizeof(uint64_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dn_ptrs_, mh_->wave_dn, (size_t) e_off * sizeof(uint64_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(micro_bounds_d_, mh_->wave_bounds, (size_t) b_off * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eb_.tok, mh_->wave_tok, (size_t) p_off * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eb_.dst, mh_->wave_dst, (size_t) p_off * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    if (!mh_->off_ids.empty()) {
        cudaEventRecord(done_[0], st);
        cudaEventRecord(done_[1], st);
    }
    const uint64_t blob_bytes = m_.pack().experts[(size_t) l].blob_bytes;
    int off_cursor = 0;
    for (const MicroHost::Wave& wv : mh_->waves) {
        if (wv.ring_half >= 0) {
            const int h = wv.ring_half;
            cudaStreamWaitEvent(copy_, done_[h], 0);
            for (int s = 0; s < wv.n; ++s) {
                const int e = mh_->off_ids[(size_t) (off_cursor + s)];
                const uint8_t* src = tier->host_blob(l, e);
                uint8_t* staged = staging_ + ((size_t) h * stage_n_ + (size_t) s) * slot;
                if (tier->pinned_blob(l, e) != nullptr) {
                    batch_dst_.push_back(staged);
                    batch_src_.push_back(src);
                    batch_len_.push_back((size_t) blob_bytes);
                } else {
                    cudaMemcpyAsync(staged, src, (size_t) blob_bytes, cudaMemcpyHostToDevice, copy_);
                }
            }
            off_cursor += wv.n;
            flush_copies(cudaMemcpyHostToDevice, copy_);
            cudaEventRecord(copied_[h], copy_);
            cudaStreamWaitEvent(st, copied_[h], 0);
        }
        run_w4_experts(g, reinterpret_cast<const unsigned long long*>(up_ptrs_ + wv.e_off),
                       reinterpret_cast<const unsigned long long*>(dn_ptrs_ + wv.e_off), route_act_, rows, wv.n,
                       wv.pw, micro_bounds_d_ + wv.b_off, micro_blk_d_ + wv.b_off, eb_.tok + wv.p_off,
                       eb_.dst + wv.p_off, eb_.xq_h, out, colmajor_dn, down_sectors, st);
        if (wv.ring_half >= 0) cudaEventRecord(done_[wv.ring_half], st);
    }
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    if (micro_) {
        micro_experts(l, lat, ids, rows, out, st);
        return;
    }
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    const bool colmajor_dn = m_.tier() && m_.tier()->sparse_down();
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, err)) throw std::runtime_error(err);
        }
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st, float** extra_scores,
                                    int64_t* extra_score_cap) {
    k_panels = nullptr;
    q_panels = nullptr;
    if (extra_scores) *extra_scores = nullptr;
    if (extra_score_cap) *extra_score_cap = 0;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t need = key_aligned + q_bytes;
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    const uintptr_t sc0 = reinterpret_cast<uintptr_t>(w_->scores);
    const uintptr_t sc1 = sc0 + (size_t) std::max<int64_t>(0, w_->score_cap) * sizeof(float);
    const auto disjoint = [](uintptr_t a0, uintptr_t a1, uintptr_t b0, uintptr_t b1) { return a1 <= b0 || b1 <= a0; };

    // Dead mid-span inside w_->proj: past QKV [0, qkv_end) and before w_->att (when split laid w_->att inside w_->proj).
    const size_t qkv_end = align256_b((size_t) w_->R * ((size_t) g.n_head * g.head_dim + 2 * (size_t) g.head_dim) * 4u);
    const uintptr_t proj0 = reinterpret_cast<uintptr_t>(w_->proj);
    const uintptr_t att0 = reinterpret_cast<uintptr_t>(w_->att);
    const uintptr_t dead0 = proj0 + qkv_end;
    const size_t dead_bytes = (w_->att > w_->proj && dead0 < att0 && disjoint(dead0, att0, qf0, qf1))
                                  ? (size_t) (att0 - dead0)
                                  : 0;

    uintptr_t panel_base = 0;
    size_t extra_off = 0, extra_len = 0;
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    if (need <= go_bytes && disjoint(go0, go1, qf0, qf1)) {
        panel_base = go0;
        extra_off = dead0;
        extra_len = dead_bytes;
    } else if (dead_bytes >= need && disjoint(dead0, dead0 + need, sc0, sc1)) {
        panel_base = dead0;
        const size_t used = align256_b(need);
        if (dead_bytes > used) {
            extra_off = dead0 + used;
            extra_len = dead_bytes - used;
        }
    } else {
        return false;
    }
    k_panels = reinterpret_cast<uint32_t*>(panel_base);
    q_panels = reinterpret_cast<float*>(panel_base + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    if (extra_scores && extra_score_cap && extra_len > (size_t) std::max<int64_t>(0, w_->score_cap) * sizeof(float)) {
        *extra_scores = reinterpret_cast<float*>(extra_off);
        *extra_score_cap = (int64_t) (extra_len / sizeof(float));
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
