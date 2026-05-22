#include <print>

#include "core/gguf_parser.h"
#include "backend/backend.h"

int main()
{

    DeviceManager::instance().print_devices();

    GGUFParser parser("/hd_2t/lj/yzj_20260421/CoreInfer/models/models/Qwen3-0.6B-BF16.gguf");

    return 0;
}