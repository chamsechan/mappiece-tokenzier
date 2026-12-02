# MapPiece

MapPiece 是面向小端 Linux 的 C++17 分词器，为 Gemma 3 270M、Qwen3-0.6B 和 Qwen3.5-0.8B 提供统一的编码与解码接口，保留各模型的原始 token ID。部署所需的模型数据只有一个 `tokenizer.compact` 文件。

## 词表存储与 BPE 编码

MapPiece 在离线阶段将词表和查询索引写入紧凑文件。加载模型时，编码器通过 `mmap` 将文件只读映射到进程地址空间，直接访问其中的字节和索引，避免在堆上重建整份词表。每次合并只更新当前请求的片段和候选队列。

![上层为进程内存，下层为磁盘文件。Qwen3 的词表和合并规则经离线编译写入 tokenizer.compact，加载时建立只读映射。编码 bandana 时，工作区经五次合并得到 band 和 ana。](docs/images/bandana-bpe.gif)

图中每条 Qwen 合并规则由两个输入 ID 和一个结果 ID 组成。例如，`rank 20` 对应 `(64, 77) → 276`，即 `a + n → an`。编码器选择相邻片段中 rank 最小的一对，并列时优先选择左侧。Gemma 按模型分数从高到低选择。

<details>
<summary>bandana 的完整合并序列（Qwen3-0.6B）</summary>

| rank | 合并规则 | 合并后的片段 |
|---:|---|---|
| 20 | `a + n → an` | `b · an · d · a · n · a` |
| 20 | `a + n → an` | `b · an · d · an · a` |
| 181 | `an + d → and` | `b · and · an · a` |
| 3106 | `an + a → ana` | `b · and · ana` |
| 6797 | `b + and → band` | `band · ana` |

`band` 与 `ana` 之间没有合并规则，最终 ID 为 `[7053, 3362]`。

</details>

## 快速开始

构建需要 CMake 3.18+ 和 C++17 编译器。模型准备脚本使用 Python（已验证 3.12），下载固定版本的分词资源并校验 SHA-256。

```bash
git clone https://github.com/chamsechan/mappiece-tokenzier.git
cd mappiece-tokenzier
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/prepare_models.py --model qwen3-0.6b
```

使用同一模型编码和解码。CLI 输出 JSON。

```bash
./build/compact-tokenize --model-dir models/qwen3-0.6b --text 'bandana'    # ids: [7053, 3362]
./build/compact-tokenize --model-dir models/qwen3-0.6b --decode '7053,3362'  # text: "bandana"
```

运行 `python3 demo/trace_bpe.py bandana` 可复现图中的合并序列，并与 C++ 编码结果核对。[参考实现对照与动图生成](demo/README.md)

## 支持范围与内存占用

| 模型 | 准备参数 `--model` | 运行参数 `--model-dir` | 磁盘文件 | MapPiece 峰值 RSS | 原分词器峰值 RSS |
|---|---|---|---:|---:|---|
| Gemma 3 270M | `gemma3-270m` | `models` | 6.76 MiB | 10.06 MiB | 55.16 MiB（SentencePiece C++） |
| Qwen3-0.6B | `qwen3-0.6b` | `models/qwen3-0.6b` | 5.31 MiB | 8.41 MiB | 140.71 MiB（HF Python/Rust） |
| Qwen3.5-0.8B | `qwen3.5-0.8b` | `models/qwen3.5-0.8b` | 7.61 MiB | 10.70 MiB | 133.39 MiB（HF Python/Rust） |

测量均在 Linux aarch64 上完成。MapPiece 采用 Release 构建，覆盖加载校验和三轮完整词表遍历，驻留的文件映射页计入进程 RSS。原分词器取五轮 256 字节编码基准的进程峰值 RSS：Gemma 为 SentencePiece C++ 0.2.0（加载后 55.12 MiB）；Qwen 为 Python 调用官方 HF `tokenizers` 0.23.3，包含 Python/Rust 运行时（加载后分别为 98.00 MiB、121.22 MiB，加载增量分别为 81.82 MiB、105.04 MiB）。[三模型测量记录](docs/multi-model.zh.md) · [Gemma 基准](docs/gemma-guide.zh.md)

- 编码输入为最多 **256 字节**的有效 UTF-8。解码接受完整 ID 序列，无此长度限制。
- Gemma 默认添加 BOS。Qwen 执行 NFC 归一化，默认不添加 BOS。解码默认过滤特殊 token。
- Qwen3.5 支持文本和特殊 token。聊天模板及图像、视频预处理由调用方负责。

## C++ 集成

将仓库置于 `third_party/mappiece-tokenizer`，在 C++17 应用中链接 `compact_tokenizer`。

```cmake
add_subdirectory(third_party/mappiece-tokenizer)
target_link_libraries(my_app PRIVATE compact_tokenizer)
```

```cpp
#include "compact_tokenizer.h"
#include <iostream>

int main() {
    compact::Tokenizer tokenizer("models/qwen3-0.6b");
    auto ids = tokenizer.encode("bandana");
    std::cout << tokenizer.decode(ids) << '\n';
}
```

## 验证与贡献

以下命令运行三模型差分测试。涉及编码、解码或文件格式的 PR，请附模型名称、复现输入和预期结果。

```bash
.venv/bin/python scripts/prepare_models.py --model all
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j2
.venv/bin/python tests/compare.py
.venv/bin/python tests/decode_compare.py --quick
.venv/bin/python tests/qwen_compare.py --quick
```

- [三模型使用与验证指南](docs/multi-model.zh.md)
- [Gemma 内存基准与 SentencePiece 参考实现](docs/gemma-guide.zh.md)
- [Gemma 紧凑文件格式](docs/compact-format.md) 与 [Qwen 紧凑文件格式](docs/qwen-compact-format.md)

## 许可证

项目自有代码及文档采用 [MIT 许可证](LICENSE)。分词文件及其衍生数据适用上游模型条款（[Gemma](https://huggingface.co/google/gemma-3-270m-it)、[Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B)、[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B)）。Unicode 数据适用 [Unicode 许可证](docs/UNICODE-LICENSE.txt)。
