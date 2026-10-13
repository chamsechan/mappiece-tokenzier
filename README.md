# Gemma 3 270M IT tokenizer（C++17）

输入最多 **256 字节的 UTF-8 字符串**，输出 token IDs、token 文本、运行时内存和耗时。核心和命令行均为 C++，使用 Google SentencePiece C++ 库执行模型的 BPE 分词；额外实现 Hugging Face added-token 最长匹配和默认 BOS。不加载模型权重，不运行神经网络，运行时不依赖 Python。

## 编译与运行

Ubuntu / Debian 安装依赖：

```bash
sudo apt-get install build-essential cmake libsentencepiece-dev python3 python3-venv pkg-config
python3 scripts/prepare_models.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
./build/gemma-tokenize --text '你好，世界！'
```

输出中的关键字段：

```json
{
  "input_bytes": 18,
  "add_bos": true,
  "token_count": 5,
  "ids": [2, 144626, 236900, 12811, 237354],
  "tokens": ["<bos>", "你好", "，", "世界", "！"]
}
```

实际输出还包含 `memory_kib` 和 `timing`。英文 `Hello, world!` 的 IDs 为 `[2, 9259, 236764, 1902, 236888]`。

```bash
# 不添加 BOS
./build/gemma-tokenize --text 'Hello, world!' --no-bos
# 从 stdin 读到 EOF，保留换行及 NUL；不要用会额外添加换行的 echo
printf 'Hello, world!' | ./build/gemma-tokenize
# 先分词一次，再重复 10000 次测平均耗时
./build/gemma-tokenize --text '你好，世界！' --repeat 10000
# 从任意工作目录运行时，显式指定分词文件目录
./build/gemma-tokenize --model-dir /path/to/models --text '你好'
```

超过 256 字节或不合法的 UTF-8 会报错并返回非零退出码，不会静默截断。stdin 最多读取 257 字节以检测越界。空串默认输出 `[2]`，加 `--no-bos` 后输出空数组。

256 个 C/C++ `char` 指 256 字节，不等于 256 个 Unicode 字符。通常汉字占 3 字节。传统的 `char buffer[256]` 若需要末尾 `\0`，只能存 255 字节文本；若需 256 字节文本加 `\0`，请分配 `char buffer[257]`。长度显式传入的 API 可以使用完整的 256 字节数组。

## C++ 接口

头文件：`include/gemma_tokenizer.h`；CMake 库目标：`gemma_tokenizer`。

```cpp
#include "gemma_tokenizer.h"
#include <iostream>

int main() {
    gemma::Tokenizer tokenizer("models"); // 加载一次，后续重复复用
    const std::string text = "你好，世界！";
    auto ids = tokenizer.encode(text);    // 默认添加 BOS，不添加 EOS
    for (int id : ids)
        std::cout << id << "\t" << tokenizer.piece(id) << "\n";
    // 固定数组可用 tokenizer.encode(std::string_view(buffer, actual_length));
}
```

本接口针对单个文本，不自动套用 IT 聊天模板，也不做 padding。输出 IDs 可供模型后续推理使用；对话推理需要调用方构造聊天模板。`--no-bos` 只禁用自动前缀，输入中显式写出的 `<bos>` 仍会被识别。token 文本中的 `▁` 是词表的空格表示，`<0xXX>` 是字节回退 token。

## 内存实测

本项目 `results/benchmark.json` 保存了当前环境下的真实结果：Linux aarch64、GCC 13.3.0、SentencePiece 0.2.0、Release 编译；每个样本启动独立 C++ 进程，输入恰好 256 字节，加载一次，首次分词后再重复 10000 次。

| 输入 | token 数（含 BOS） | 加载后 RSS | 进程峰值 RSS | 重复分词平均耗时 |
|---|---:|---:|---:|---:|
| 英文 | 58 | 55.11 MiB | 55.15 MiB | 73.97 μs |
| 中文 | 87 | 55.12 MiB | 55.15 MiB | 34.37 μs |
| 中英混合 | 73 | 55.12 MiB | 55.16 MiB | 55.04 μs |

加载前约 3.6 MiB，加载后约 55.1 MiB；加载分词器的 RSS 增量约 51.5 MiB。加载耗时约 120–133 ms。256 字节输入很短，但完整词表仍需加载，因此不能根据输入长度推断整个分词器仅占几 KB。

运行 `python3 scripts/benchmark.py` 可重新测量并覆盖结果文件。详细字段：

- `before_load`：加载前 RSS。
- `after_load`：加载 SentencePiece 模型与 added-token 匹配结构后的 RSS。
- `after_first_encode`：首次分词后的 RSS。
- `after_repeated_encode`：重复分词后的 RSS。
- `peak_rss`：读取 `/proc/self/status` 的 `VmHWM`，是当前可执行程序截至分词完成时的地址空间峰值，包含加载阶段。测量发生在 JSON 输出之前。

单位为 KiB（1024 字节），RSS 取自 `/proc/self/statm`，包括 C++ 运行库、共享库、模型和数据结构；这是整个进程的物理常驻内存，不是精确的堆分配量，也不是模型文件大小。两次 RSS 之差不能当作分词算法的精确临时内存需求。结果随系统、分配器和库版本变化；内存测量代码要求 Linux。使用 `VmHWM` 是为了避免 Linux `getrusage().ru_maxrss` 可能包含 exec 前启动器峰值的问题。

## 验证

Python 仅用于下载、对照测试和启动测量，生产分词不调用 Python。

```bash
python3 -m venv .venv
.venv/bin/pip install tokenizers==0.23.3
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j2
.venv/bin/python tests/compare.py
python3 scripts/benchmark.py
```

对照测试覆盖全部 6415 个 added tokens、中英文、随机混合文本、空白、换行、NUL、组合字符、emoji、空串、256 字节输入及 BOS 开关。共 14066 组 IDs 与 Hugging Face `tokenizers` 参考实现一致，另外验证 7 类越界/非法 UTF-8 输入被拒绝，并检查生产 CLI 的 JSON 和退出码。

## 分词文件与来源

- [Google 官方模型仓库](https://huggingface.co/google/gemma-3-270m-it)：官方文件下载需要获得访问权限并接受相关许可。
- 本项目准备脚本使用 [ONNX Community 的公开转换仓库](https://huggingface.co/onnx-community/gemma-3-270m-it-ONNX/tree/2dbbfdb1b59bd034eb959428c6a7da9dd7ea27f0)，固定 revision，并检查 SHA-256。仅下载约 4.47 MiB 的 `tokenizer.model` 和约 19.38 MiB 的 `tokenizer.json`，不下载权重。
- 已通过 Hugging Face 文件树 API 核对：官方 revision `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` 与上述转换仓库的 `tokenizer.model` LFS 指针 Git 对象均为 `14f810a829755bae3fafd6f97096dbd2eac556bd`，说明引用同一模型内容。官方受限 JSON 未直接下载；转换仓库 JSON 与官方 JSON 不是逐字节相同，测试基准明确为固定版本的公开转换 JSON。
- `prepare_models.py` 将 JSON 的 added tokens 导出为 `added_tokens.hex`。运行程序只读取 `tokenizer.model` 和 `added_tokens.hex`，无需加载大型 JSON。`models/provenance.json` 保存来源与哈希。
- [Google SentencePiece C++ API](https://github.com/google/sentencepiece/blob/master/doc/cpp.md)。分词文件的使用应遵循原模型仓库许可。
