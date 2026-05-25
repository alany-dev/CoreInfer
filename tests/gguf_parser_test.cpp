#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "gtest/gtest.h"

#include "core/gguf_parser.h"

namespace
{

std::filesystem::path repo_root()
{
    return std::filesystem::path(__FILE__).parent_path().parent_path();
}

std::filesystem::path default_gguf_path()
{
    return repo_root() / "models" / "models" / "Qwen3-0.6B-BF16.gguf";
}

uint32_t gguf_alignment(const GGUFInfo &info)
{
    if (info.metadata.contains("general.alignment")
        && info.metadata["general.alignment"].is_number_unsigned()) {
        return info.metadata["general.alignment"].get<uint32_t>();
    }
    return 32;
}

} // namespace

TEST(GGUFParserTest, ParsesRealModelHeader)
{
    const auto gguf_path = default_gguf_path();
    ASSERT_TRUE(std::filesystem::exists(gguf_path)) << gguf_path;

    GGUFParser parser(gguf_path.string());
    GGUFInfo &info = parser.info();

    EXPECT_EQ(info.version, 3u);
    EXPECT_GT(info.tensor_count, 0u);
    EXPECT_GT(info.metadata_kv_count, 0u);
    EXPECT_FALSE(info.metadata.empty());
    EXPECT_TRUE(info.metadata.contains("general.architecture"));
    EXPECT_TRUE(info.metadata.contains("general.name"));
    EXPECT_NE(info.get_model_architecture(), "unknown");
    EXPECT_NE(info.get_model_name(), "unknown");
    EXPECT_EQ(parser.data_offset(), info.offset);
    EXPECT_EQ(info.offset % gguf_alignment(info), 0u);

    ASSERT_FALSE(info.tensors_info.empty());

    const uint64_t file_size = std::filesystem::file_size(gguf_path);
    ASSERT_GT(file_size, static_cast<uint64_t>(info.offset));
    const uint64_t payload_size = file_size - info.offset;

    uint64_t previous_offset = 0;
    bool first_tensor        = true;
    for (const TensorInfo &tensor : info.tensors_info) {
        EXPECT_FALSE(tensor.name.empty());
        EXPECT_FALSE(tensor.dimensions.empty());
        EXPECT_GT(tensor.bytes(), 0u);
        EXPECT_LT(tensor.offset, payload_size);
        if (!first_tensor) {
            EXPECT_LE(previous_offset, tensor.offset);
        }
        previous_offset = tensor.offset;
        first_tensor    = false;
    }
}

TEST(GGUFParserTest, ReadsTensorPayloadFromRealModel)
{
    const auto gguf_path = default_gguf_path();
    ASSERT_TRUE(std::filesystem::exists(gguf_path)) << gguf_path;

    GGUFParser parser(gguf_path.string());
    GGUFInfo &info = parser.info();
    ASSERT_FALSE(info.tensors_info.empty());

    const TensorInfo &tensor   = info.tensors_info.front();
    const size_t bytes_to_read = std::min<size_t>(tensor.bytes(), 64);
    ASSERT_GT(bytes_to_read, 0u);

    std::vector<std::byte> buffer(bytes_to_read);
    EXPECT_NO_THROW(parser.read_tensor_data(tensor.offset, buffer.data(), buffer.size(), nullptr));
}

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
