# CoreInfer

## Start

下载默认 GGUF 模型文件：

```bash
pip install modelscope
modelscope download --model unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-BF16.gguf --local_dir ./models
```

如果本机 `/tmp` 空间不够，先准备项目内临时目录：

```bash
mkdir -p build/.tmp
```

## Build

CPU Debug 构建：

```bash
TMPDIR=$PWD/build/.tmp python build.py --debug
```

CPU Debug 构建并生成测试二进制：

```bash
TMPDIR=$PWD/build/.tmp python build.py --tests --debug
```

CUDA Debug 构建并生成测试二进制：

```bash
TMPDIR=$PWD/build/.tmp python build.py --tests --backend cuda --debug
```

清理构建目录：

```bash
python build.py --clean
```

## Test

运行全部 CPU Debug 测试：

```bash
TMPDIR=$PWD/build/.tmp python build.py --run-tests --debug
```

说明：

```text
--tests 只负责编译测试目标，不执行测试
--run-tests 会在构建完成后执行 ctest
```

只运行 GGUF 解析器测试：

```bash
source build/cpu-debug/generators/conanbuild.sh
ctest --test-dir build/cpu-debug -R gguf_parser_test --output-on-failure
```

直接运行 GGUF 解析器测试二进制：

```bash
env LD_LIBRARY_PATH=$PWD/build/cpu-debug/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu \
    $PWD/build/cpu-debug/bin/gguf_parser_test
```

## Debug

命令行先完成 CUDA Debug 构建：

```bash
TMPDIR=$PWD/build/.tmp python build.py --tests --backend cuda --debug
```

VS Code 调试只用这一条：

```text
按 F5
选择 CoreInfer: Build + Debug main
```

当前 `.vscode/tasks.json` 默认会在调试前执行：

```bash
python build.py --tests --backend cuda --debug
```

说明：

```text
这里的 --tests 只是为了确保 main 和测试目标都已编译好，调试 main 时不会自动运行测试
```
