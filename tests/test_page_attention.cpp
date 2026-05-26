#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "gtest/gtest.h"

#include "core/page_attention.h"
#include "core/resource.h"

namespace {

class DummyCpuResource final : public IMemoryResource
{
public:
    void *allocate(size_t size, size_t) override
    {
        storage_ = std::make_unique<std::byte[]>(size);
        return storage_.get();
    }

    void deallocate(void *, size_t) override
    {
        storage_.reset();
    }

    size_t id() const override { return 0; }
    Device device() const override { return Device::CPU; }

private:
    std::unique_ptr<std::byte[]> storage_;
};

MemoryPool make_pool(size_t bytes)
{
    return MemoryPool(std::make_unique<DummyCpuResource>(), bytes, "test-kv-pool");
}

} // namespace

TEST(BlockPoolTest, AllocFreeReusesReleasedBlock)
{
    std::array<std::byte, 65536> buf{};
    BlockPool pool(buf.data(), buf.size(), 100, 8, 128, DataType::GGML_TYPE_BF16);

    EXPECT_EQ(pool.num_blocks(), 0);
    EXPECT_EQ(pool.num_free(), 0);

    const int32_t id0 = pool.alloc();
    const int32_t id1 = pool.alloc();

    EXPECT_EQ(id0, 0);
    EXPECT_EQ(id1, 1);
    EXPECT_EQ(pool.num_blocks(), 2);
    EXPECT_EQ(pool.num_free(), 0);

    pool.free(id0);
    EXPECT_EQ(pool.num_free(), 1);
    EXPECT_EQ(pool.alloc(), id0);
    EXPECT_EQ(pool.num_free(), 0);
}

TEST(BlockPoolTest, AllocReturnsMinusOneBeyondCapacity)
{
    std::array<std::byte, 65536> buf{};
    BlockPool pool(buf.data(), buf.size(), 10, 8, 128, DataType::GGML_TYPE_BF16);

    for (int i = 0; i < 10; ++i) {
        EXPECT_GE(pool.alloc(), 0);
    }
    EXPECT_EQ(pool.alloc(), -1);
}

TEST(BlockPoolTest, ResetRestoresAllAllocatedBlocksToFreeList)
{
    std::array<std::byte, 65536> buf{};
    BlockPool pool(buf.data(), buf.size(), 10, 8, 128, DataType::GGML_TYPE_BF16);

    EXPECT_EQ(pool.alloc(), 0);
    EXPECT_EQ(pool.alloc(), 1);
    EXPECT_EQ(pool.alloc(), 2);

    pool.reset();

    EXPECT_EQ(pool.num_blocks(), 3);
    EXPECT_EQ(pool.num_free(), 3);
    EXPECT_GE(pool.alloc(), 0);
}

TEST(PagedAttentionManagerTest, AppendPagesTracksTokenCountAndLogicalBlocks)
{
    PagedAttentionManager mgr;
    mgr.init_layer(0, 8, 128, DataType::GGML_TYPE_BF16);

    auto &layer = mgr.get_layer(0);
    EXPECT_TRUE(layer.active);
    EXPECT_EQ(layer.num_cached, 0);

    mgr.append_kv_pages(0, 1);
    EXPECT_EQ(layer.num_cached, 1);

    mgr.append_kv_pages(0, 31);
    EXPECT_EQ(layer.num_cached, 32);
    EXPECT_EQ(layer.page_table.size(), 2U);
}

TEST(PagedAttentionManagerTest, TracksIndependentLayerStateAndReset)
{
    PagedAttentionManager mgr;
    mgr.init_layer(0, 8, 128, DataType::GGML_TYPE_F16);
    mgr.init_layer(1, 4, 64, DataType::GGML_TYPE_F32);

    EXPECT_TRUE(mgr.is_active(0));
    EXPECT_TRUE(mgr.is_active(1));
    EXPECT_FALSE(mgr.is_active(2));

    mgr.append_kv_pages(0, 5);
    mgr.append_kv_pages(1, 20);

    EXPECT_EQ(mgr.get_layer(0).num_cached, 5);
    EXPECT_EQ(mgr.get_layer(1).num_cached, 20);

    mgr.reset();

    EXPECT_EQ(mgr.get_layer(0).num_cached, 0);
    EXPECT_TRUE(mgr.get_layer(1).page_table.empty());
}

TEST(PagedAttentionManagerTest, ReserveLayerCreatesBlockPoolsAndPageTableEntries)
{
    auto pool = make_pool(1 << 20);
    PagedAttentionManager mgr(&pool);
    mgr.init_layer(3, 2, 4, DataType::GGML_TYPE_F32);
    mgr.reserve_layer(3, 4);

    auto &layer = mgr.get_layer(3);
    EXPECT_EQ(layer.k_pool.num_blocks(), 0);
    EXPECT_EQ(layer.v_pool.num_blocks(), 0);

    mgr.append_kv_pages(3, PAGE_BLOCK_SIZE + 1);

    EXPECT_EQ(layer.num_cached, PAGE_BLOCK_SIZE + 1);
    EXPECT_EQ(layer.page_table.size(), 2U);
    EXPECT_EQ(layer.k_pool.num_blocks(), 2);
    EXPECT_EQ(layer.v_pool.num_blocks(), 2);
}
