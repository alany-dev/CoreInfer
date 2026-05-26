
#include <algorithm>
#include <cstddef>
#include <cstring>
#include "core/page_attention.h"

#ifdef BACKEND_CUDA
#include <cuda_runtime.h>
#endif

static void device_memcpy(void* dst, const void* src, size_t bytes, Device dev) {
    if (dev == Device::CPU) {
        std::memcpy(dst, src, bytes);
    }
#ifdef BACKEND_CUDA
    else if (dev == Device::CUDA) {
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
    }
#endif
    else {
        std::memcpy(dst, src, bytes);
    }
}

BlockPool::BlockPool(void* buffer, size_t buffer_bytes, int32_t block_capacity,
                     int32_t n_kv_heads, int32_t head_dim, DataType dtype, size_t dev_handle)
    : block_capacity_(block_capacity)
    , n_kv_heads_(n_kv_heads)
    , head_dim_(head_dim)
    , dev_handle_(dev_handle)
    , elem_size_(data_type_size(dtype))
    , buffer_(static_cast<std::byte*>(buffer))
    , buffer_bytes_(buffer_bytes)
{
    block_bytes_ = static_cast<size_t>(PAGE_BLOCK_SIZE) * n_kv_heads_ * head_dim_ * elem_size_;
    free_list_.reserve(block_capacity);
}

int32_t BlockPool::alloc() {
    if (!free_list_.empty()) {
        int32_t id = free_list_.back();
        free_list_.pop_back();
        return id;
    }
    if (block_capacity_ > 0 && num_blocks_ >= block_capacity_)
        return -1;
    return num_blocks_++;
}

void BlockPool::free(int32_t block_id) {
    if (block_id >= 0 && block_id < num_blocks_)
        free_list_.push_back(block_id);
}

void BlockPool::reset() {
    free_list_.clear();
    for (int32_t i = 0; i < num_blocks_; ++i)
        free_list_.push_back(i);
}

void* BlockPool::block_data(int32_t block_id) const {
    if (block_id < 0 || block_id >= num_blocks_ || !buffer_)
        return nullptr;
    return buffer_ + static_cast<size_t>(block_id) * block_bytes_;
}


PagedAttentionManager::PagedAttentionManager(MemoryPool* pool)
    : pool_(pool)
{
}

void PagedAttentionManager::init_layer(int32_t layer_id, int32_t n_kv_heads, int32_t head_dim, DataType dtype) {
    auto& s = layers_[layer_id];
    s.n_kv_heads = n_kv_heads;
    s.head_dim = head_dim;
    s.dtype = dtype;
    s.active = true;
    s.num_cached = 0;
}

void PagedAttentionManager::reserve_layer(int32_t layer_id, int32_t max_blocks) {
    auto& state = layers_[layer_id];
    if (!state.active || !pool_) return;

    size_t block_bytes = static_cast<size_t>(PAGE_BLOCK_SIZE) * state.n_kv_heads * state.head_dim * data_type_size(state.dtype);
    size_t total_bytes = static_cast<size_t>(max_blocks) * block_bytes;

    MemoryBlock k_block = pool_->allocate(total_bytes, 32);
    MemoryBlock v_block = pool_->allocate(total_bytes, 32);

    size_t dh = pool_->device_handle();
    state.k_pool = BlockPool(k_block.ptr, total_bytes, max_blocks, state.n_kv_heads, state.head_dim, state.dtype, dh);
    state.k_pool.set_device_offset(k_block.offset);
    state.v_pool = BlockPool(v_block.ptr, total_bytes, max_blocks, state.n_kv_heads, state.head_dim, state.dtype, dh);
    state.v_pool.set_device_offset(v_block.offset);
}

// 把一段连续生成的 K/V Tensor 追加写入到分页缓存中。
//
// 源数据布局约定:
//   K_data / V_data 采用 [n_kv_heads, Skv, head_dim] 的连续存储布局。
//   因此同一个 head 内，相邻 token 间隔为 head_dim 个元素；
//   不同 head 间隔为 Skv * head_dim 个元素。
// 
// 目标缓存布局约定:
//   每个物理 block 最多容纳 PAGE_BLOCK_SIZE 个 token。
//   单个 block 内按 [token_in_block, n_kv_heads, head_dim] 排列。
//   page_table 把逻辑 block 映射到 K/V 两个独立的物理 block。
//
// 追加写入流程:
// 1. 先记录追加前已缓存 token 数 prev_cached。
// 2. 调用 append_kv_pages() 为即将写入的 Skv 个 token 预留 page/block。
//    注意这个调用会同步更新 state.num_cached，所以后续计算逻辑位置时
//    必须使用 prev_cached，而不是直接使用更新后的 num_cached。
// 3. 逐 token 计算其落入的逻辑 block 和 block 内偏移。
// 4. 再逐 head 把源 tensor 中对应切片拷贝到目标 block 的正确位置。
void PagedAttentionManager::append_kv_from_tensor(
    int32_t layer_id, const void* K_data, const void* V_data,
    int32_t n_kv_heads, int32_t Skv, int32_t head_dim, DataType dtype
) {
    auto& state = layers_[layer_id];

    if (!state.active || Skv <= 0) return;

    Device dev = pool_ ? pool_->device() : Device::CPU;
    size_t elem_size = data_type_size(dtype);
    size_t head_dim_bytes = static_cast<size_t>(head_dim) * elem_size;
    size_t head_stride_bytes = static_cast<size_t>(Skv) * head_dim * elem_size;
    int32_t prev_cached = state.num_cached;

    // 为本次追加的 Skv 个 token 预分配 page。
    // 这里会扩展 page_table，并把 state.num_cached 增加 Skv。
    this->append_kv_pages(layer_id, Skv);

    for (int32_t p = 0; p < Skv; ++p) {
        // global_pos 是该 token 在整个 KV cache 中的绝对位置。
        // 它由“追加前已有 token 数”加上“当前 token 在本批次内的偏移”得到。
        int32_t global_pos = prev_cached + p;
        int32_t logical_block = global_pos / PAGE_BLOCK_SIZE;
        int32_t offset_in_block = global_pos % PAGE_BLOCK_SIZE;

        const PageEntry& entry = state.page_table[logical_block];
        // block_data() 返回的是整个物理 block 的起始地址。
        // 目标地址先跳到当前 token 在 block 内的位置，
        // 再在下面的 head 循环中加上各个 head 的偏移。
        uint8_t* k_dst = static_cast<uint8_t*>(state.k_pool.block_data(entry.k_block_id)) + static_cast<size_t>(offset_in_block) * n_kv_heads * head_dim * elem_size;
        uint8_t* v_dst = static_cast<uint8_t*>(state.v_pool.block_data(entry.v_block_id)) + static_cast<size_t>(offset_in_block) * n_kv_heads * head_dim * elem_size;

        // 对每个 KV head 分别拷贝一段长度为 head_dim 的向量。
        //
        // 源地址:
        //   h * head_stride_bytes           -> 跳到第 h 个 head
        //   p * head_dim_bytes              -> 跳到该 head 下第 p 个 token
        //
        // 目标地址:
        //   当前 token 的块内起点 k_dst/v_dst
        //   + h * head_dim_bytes            -> 跳到当前 token 下第 h 个 head
        for (int32_t h = 0; h < n_kv_heads; ++h) {
            device_memcpy(k_dst + h * head_dim_bytes,
                          static_cast<const uint8_t*>(K_data) + h * head_stride_bytes + static_cast<size_t>(p) * head_dim_bytes,
                          head_dim_bytes, dev);
            device_memcpy(v_dst + h * head_dim_bytes,
                          static_cast<const uint8_t*>(V_data) + h * head_stride_bytes + static_cast<size_t>(p) * head_dim_bytes,
                          head_dim_bytes, dev);
        }
    }
}

// 仅为“顺序追加”的 count 个 token 预留 page/block，不负责写入实际 K/V 数据。
//
// 逻辑上，这个函数处理的是区间:
//   [state.num_cached, state.num_cached + count)
//
// 对这个区间中的每个 token：
// 1. 计算它在整个 KV cache 中的绝对位置 global_pos。
// 2. 根据 global_pos 判断它属于哪个逻辑 block。
// 3. 只有当它正好是某个 block 的第一个 token（offset_in_block == 0）时，
//    才需要新分配一个 K block 和一个 V block，并在 page_table 中建立映射。
//
// 也就是说，一个 block 被分配出来之后，后续落在同一 block 内的 token
// 会复用这对物理 block，不会重复申请。
void PagedAttentionManager::append_kv_pages(int32_t layer_id, int32_t count) {
    auto& state = layers_[layer_id];
    if (!state.active || count <= 0) return;

    for (int32_t p = 0; p < count; ++p) {
        // 这里的 global_pos 表示“如果本批次顺序追加”，第 p 个 token
        // 会落到整个缓存中的哪个绝对位置。
        int32_t global_pos = state.num_cached + p;
        int32_t logical_block = global_pos / PAGE_BLOCK_SIZE;
        int32_t offset_in_block = global_pos % PAGE_BLOCK_SIZE;

        if (offset_in_block == 0) {
            // 进入一个新的逻辑 block 时，分别为 K/V 申请一个物理 block。
            int32_t k_id = state.k_pool.alloc();
            int32_t v_id = state.v_pool.alloc();
            if (k_id < 0 || v_id < 0) break;
            // page_table[logical_block] 记录“逻辑 block -> 物理 K/V block”的映射。
            // 顺序追加场景下，logical_block 只会按递增顺序出现，因此这里直接 push_back。
            if (logical_block >= static_cast<int32_t>(state.page_table.size()))
                state.page_table.push_back({k_id, v_id});
        }
    }
    // 预留完成后，把逻辑缓存长度推进 count，表示这些位置已经被占用。
    state.num_cached += count;
}

// 把一段 K/V 数据写入到“指定绝对位置”开始的缓存区间。
//
// 和 append_kv_from_tensor() 的区别:
// 1. append_kv_from_tensor() 总是把数据追加到当前缓存末尾。
// 2. append_kv_from_pos() 允许调用方显式指定 global_pos，因此既可用于覆盖写，
//    也可用于从某个位置开始补写。
//
// 源数据布局约定:
//   当前实现按 [count, head_dim] 的线性片段读取每个 head 的数据。
//   在下面的 head 循环中，K_data / V_data 的源地址只按 p 前进，
//   没有再额外叠加 h 维度的步长；因此它更适合“单 head 视角”或调用方
//   已经把当前要写入的 head 数据切出来分别传入的场景。
//
// 目标缓存布局仍然是:
//   [token_in_block, n_kv_heads, head_dim]
//
// 如果写入位置正好跨入一个尚未分配的新 block，则会现场分配对应 page。
void PagedAttentionManager::append_kv_from_pos(
    int32_t layer_id, const void* K_data, const void* V_data,
    int32_t n_kv_heads, int32_t head_dim, DataType dtype,
    int32_t global_pos, int32_t count
) {
    auto& state = layers_[layer_id];
    if (!state.active) return;

    Device dev = pool_ ? pool_->device() : Device::CPU;
    size_t elem_size = data_type_size(dtype);
    size_t head_dim_bytes = static_cast<size_t>(head_dim) * elem_size;

    for (int32_t p = 0; p < count; ++p) {
        // pos 是当前写入 token 的绝对位置。
        int32_t pos = global_pos + p;
        int32_t logical_block = pos / PAGE_BLOCK_SIZE;
        int32_t offset_in_block = pos % PAGE_BLOCK_SIZE;

        if (offset_in_block == 0) {
            // 当写入命中新 block 的起点时，按需补分配 K/V block。
            int32_t k_id = state.k_pool.alloc();
            int32_t v_id = state.v_pool.alloc();
            if (k_id < 0 || v_id < 0) break;
            if (logical_block >= static_cast<int32_t>(state.page_table.size()))
                state.page_table.push_back({k_id, v_id});
        }

        const PageEntry& entry = state.page_table[logical_block];
        // 先定位到“当前 token 在物理 block 内的起始位置”。
        uint8_t* k_dst = static_cast<uint8_t*>(state.k_pool.block_data(entry.k_block_id)) + static_cast<size_t>(offset_in_block) * n_kv_heads * head_dim * elem_size;
        uint8_t* v_dst = static_cast<uint8_t*>(state.v_pool.block_data(entry.v_block_id)) + static_cast<size_t>(offset_in_block) * n_kv_heads * head_dim * elem_size;

        for (int32_t h = 0; h < n_kv_heads; ++h) {
            // 目标地址按 head 递进，仍然写入 block 内的 [token, head, dim] 布局。
            // 当前实现的源地址只使用 p 计算偏移，不再叠加 h 的步长，
            // 因此多 head 时要求调用方明确保证传入数据布局与这里一致。
            device_memcpy(k_dst + h * head_dim_bytes,
                          static_cast<const uint8_t*>(K_data) + static_cast<size_t>(p) * head_dim_bytes,
                          head_dim_bytes, dev);
            device_memcpy(v_dst + h * head_dim_bytes,
                          static_cast<const uint8_t*>(V_data) + static_cast<size_t>(p) * head_dim_bytes,
                          head_dim_bytes, dev);
        }
    }
    // 如果这次写入越过了当前缓存尾部，需要把 num_cached 扩展到新的尾位置；
    // 如果只是覆盖旧位置，则保持原有 num_cached 不变。
    state.num_cached = std::max(state.num_cached, global_pos + count);
}

PagedAttentionManager::LayerState& PagedAttentionManager::get_layer(int32_t layer_id) {
    return layers_[layer_id];
}

void PagedAttentionManager::reset() {
    for (auto& [id, state] : layers_) {
        state.num_cached = 0;
        state.page_table.clear();
        state.k_pool.reset();
        state.v_pool.reset();
    }
}
