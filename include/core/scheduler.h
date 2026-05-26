#pragma once
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string>
#include "graph.h"
#include "backend/backend.h"
#include "utils/utils.hpp"
#include "core/manager.h"

class GraphScheduler
{
public:
    struct Config
    {
        size_t vocab_size   = 0;    // token表的大小,一般是从gguf中获取,不会自己写
        int64_t max_seq_len = 1;    // 动态维度(-1)的解析值，用于激活池大小估算
        float top_p         = 0.9f; // 采样时的 top-p 参数
        float temperature   = 0.8f; // 采样时的 temperature 参数
        float memory_headroom = 0.05f; // 预留比例，从 available_memory 中扣除，避免吃光设备存储
        float kv_cache_pool_factor = 1.0f;
        float activation_pool_factor =
            1.0f; // 激活内存池大小 = 实际激活内存需求 * activation_pool_factor。比实际需求大一点点。
    };

    /**
     * @struct LayerCost
     * @brief  记录单个模型层的内存开销明细
     *
     * 用于统计某一层（由 layer_id 标识）在推理或训练过程中
     * 涉及的权重大小、激活值大小以及 KV Cache 大小，
     * 并提供 total() 方法快速获取三项内存占用的总和。
     */
    struct LayerCost
    {
        int layer_id            = -1; ///< 层的编号，-1 表示无效/未初始化
        size_t weight_bytes     = 0;  ///< 该层的权重参数占用内存（字节）
        size_t activation_bytes = 0;  ///< 该层的激活值占用内存（字节）
        size_t kv_cache_bytes   = 0;  ///< 该层的 KV Cache 占用内存（字节）

        /**
         * @brief  返回该层三类内存占用的总和
         * @return 权重 + 激活值 + KV Cache 的字节数
         */
        size_t total() const { return weight_bytes + activation_bytes + kv_cache_bytes; }
    };

    /**
     * @struct LayerAssignment
     * @brief  描述一段连续模型层到某个计算设备的分配方案
     *
     * 记录从 start_layer 到 end_layer（包含两端）的层被分配在
     * 哪个设备（CPU/GPU）上，以及这段层累计的内存开销
     * （权重、激活值、KV Cache）。
     */
    struct LayerAssignment
    {
        int start_layer         = 0;           ///< 起始层编号（包含）
        int end_layer           = 0;           ///< 结束层编号（包含）
        Device device           = Device::CPU; ///< 该段层所属的计算设备（CPU/GPU 等）
        size_t dev_id           = 0;           ///< 设备编号（如 GPU 序号）
        size_t kv_cache_bytes   = 0;           ///< 该段层 KV Cache 占用总内存（字节）
        size_t weight_bytes     = 0;           ///< 该段层权重参数占用总内存（字节）
        size_t activation_bytes = 0;           ///< 该段层激活值占用总内存（字节）

        /**
         * @brief 构造函数，初始化全部成员
         * @param s  起始层编号
         * @param e  结束层编号
         * @param d  设备类型
         * @param id 设备 ID
         * @param b  KV Cache 字节数
         * @param w  权重字节数
         * @param a  激活值字节数
         */
        LayerAssignment(int s, int e, Device d, size_t id, size_t b, size_t w, size_t a)
            : start_layer(s), end_layer(e), device(d), dev_id(id), kv_cache_bytes(b),
              weight_bytes(w), activation_bytes(a)
        {
        }
    };

    explicit GraphScheduler(std::unique_ptr<ComputeGraph> cg, Config cfg)
        : graph_(std::move(cg)), config_(cfg)
    {
        mmanager_ = std::make_unique<MemoryManager>();
    }

    void schedule(const std::vector<BackendInfo> &devices);
    [[nodiscard]] Config &config() { return config_; }
    [[nodiscard]] float top_p() const { return config_.top_p; }

    [[nodiscard]] const Config &config() const { return config_; }
    [[nodiscard]] const ComputeGraph &graph() const { return *graph_; }
    [[nodiscard]] float temperature() const { return config_.temperature; }

    [[nodiscard]] size_t vocab_size() const { return config_.vocab_size; }

    [[nodiscard]] int64_t max_seq_len() const { return config_.max_seq_len; }
    void export_dot(const std::string &path) const { graph_->export_dot(path); }
    [[nodiscard]] std::unique_ptr<MemoryManager> &mmanager() { return mmanager_; }
    [[nodiscard]] const std::unique_ptr<MemoryManager> &mmanager() const { return mmanager_; }
    [[nodiscard]] const std::vector<LayerAssignment> &get_assignments() const
    {
        return assignments_;
    }
    [[nodiscard]] int32_t get_device_id(int32_t layer_id)
    {
        for (auto &a : assignments_) {
            if (a.start_layer <= layer_id && a.end_layer >= layer_id) {
                return a.dev_id;
            }
        }
        throw std::runtime_error("layer_id out of range");
    }

private:
    Config config_;
    std::unique_ptr<ComputeGraph> graph_;
    std::unique_ptr<MemoryManager> mmanager_;
    std::vector<LayerAssignment> assignments_;

    void assign_global_nodes(std::unique_ptr<ComputeGraph> &graph, Device cpu) const;
    void unify_weight_devices(std::unique_ptr<ComputeGraph> &graph) const;
    std::vector<LayerCost> estimate_layer_costs(const std::unique_ptr<ComputeGraph> &graph) const;
    void apply_assignment(std::unique_ptr<ComputeGraph> &graph,
                          const std::vector<LayerAssignment> &assignments) const;
    std::vector<LayerAssignment> assign_layers(const std::vector<LayerCost> &costs,
                                               const std::vector<BackendInfo> &devices) const;

    void insert_copy_edges(std::unique_ptr<ComputeGraph> &graph) const;
    void create_memory_pools(const std::unique_ptr<ComputeGraph> &graph,
                             const std::vector<BackendInfo> &devices);
    void initialize_kv_cache();
    void print_summary(const std::vector<LayerCost> &costs,
                       const std::vector<BackendInfo> &devices) const;

    static std::string format_bytes(size_t bytes)
    {
        if (bytes >= 1ULL << 30)
            return std::format("{:.1f} GB", static_cast<double>(bytes) / (1ULL << 30));
        if (bytes >= 1ULL << 20)
            return std::format("{:.1f} MB", static_cast<double>(bytes) / (1ULL << 20));
        if (bytes >= 1ULL << 10)
            return std::format("{:.1f} KB", static_cast<double>(bytes) / (1ULL << 10));
        return std::format("{} B", bytes);
    }
};
