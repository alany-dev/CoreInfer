#include <print>

#include "core/gguf_parser.h"
#include "backend/backend.h"
#include "model/model.h"

int main()
{
    auto &device_manager = DeviceManager::instance();
    device_manager.print_devices();

    GGUFParser parser("/hd_2t/lj/yzj_20260421/CoreInfer/models/models/Qwen3-0.6B-BF16.gguf");

    GGUFInfo &info = parser.info();
    info.print_info();

    std::unique_ptr<ModelBase> model = ModelFactory::CreateFromGGUF(info);

    auto graph = model->build_graph(info); // 目前是batch固定1，seq_len动态的。

    graph->export_dot("./qwen3-graph.dot");

    return 0;
}