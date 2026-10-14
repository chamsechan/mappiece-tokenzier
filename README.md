# Gemma / Qwen 紧凑分词器：使用、对比与内存优化

本项目把 UTF-8 文本编码为 token ID，也把 token ID 序列解码为文本。
项目使用 C++17，不加载神经网络权重。

项目现已支持 **Gemma 3 270M、Qwen3-0.6B 和 Qwen3.5-0.8B**。
优化版保持各模型原有 token ID，并提供统一的编码和解码接口。
运行时根据紧凑模型文件自动选择后端，只加载所选模型。

## 三个模型的统一入口

| 项目 | Gemma 3 270M | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---|---|
| 模型目录 | `models` | `models/qwen3-0.6b` | `models/qwen3.5-0.8b` |
| 基础 / 总 token 数 | 262,144 / 262,145 | 151,643 / 151,669 | 248,044 / 248,070 |
| 算法 | SentencePiece BPE | ByteLevel BPE | ByteLevel BPE |
| Unicode 归一化 | Identity | NFC | NFC |
| 合并依据 | 原始 float32 分数 | 151,387 条合并规则 | 247,587 条合并规则 |
| 紧凑文件大小 | 6.756 MiB | 5.310 MiB | 7.606 MiB |
| 当前三轮词表遍历峰值 RSS | 10.06 MiB | 8.41 MiB | 10.70 MiB |
| 默认自动添加 BOS | 是 | 否 | 否 |
| 运行时第三方分词库 | 无 | 无 | 无 |

三个模型的生产程序都只需要 C++ 系统运行库和 Linux 系统接口。
Qwen 的 Unicode 表在离线阶段生成；运行时不依赖 ICU 或正则库。
编码输入仍限制为 256 字节的有效 UTF-8。
Qwen3.5 支持文本分词和特殊 token，不包含图像、视频预处理。

已有 `.venv` 环境时，按以下步骤准备并构建：

1. 安装离线准备依赖。

   ```bash
   .venv/bin/pip install -r requirements-dev.txt
   ```

2. 准备三个模型。

   ```bash
   .venv/bin/python scripts/prepare_models.py --model all
   ```

3. 配置生产构建。

   ```bash
   cmake -S . -B build-production -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_TESTING=OFF -DBUILD_REFERENCE_TOKENIZER=OFF
   ```

4. 编译程序。

   ```bash
   cmake --build build-production -j2
   ```

使用相同程序，通过模型目录选择实现：

```bash
./build-production/compact-tokenize --model-dir models --text '你好，世界！'
./build-production/compact-tokenize --model-dir models/qwen3-0.6b --text '你好，世界！'
./build-production/compact-tokenize --model-dir models/qwen3.5-0.8b --text '你好，世界！'
```

只准备单个模型时，将 `all` 替换为 `gemma3-270m`、`qwen3-0.6b` 或 `qwen3.5-0.8b`。
旧的 Gemma 文件、`gemma::Tokenizer` 接口和 `gemma-tokenize` 程序继续可用。
新的 C++ 调用可使用 `compact_tokenizer.h` 中的 `compact::Tokenizer`，并链接 `compact_tokenizer` 目标。

完整步骤、Qwen 优化过程、测量口径和测试结果见 [三模型使用指南](docs/multi-model.zh.md)。
Qwen 文件布局见 [Qwen 紧凑格式](docs/qwen-compact-format.md)。

![三个模型的紧凑文件与进程内存](docs/images/three-model-memory.svg)

图中数据来自当前三模型构建，包含加载校验与完整词表访问。
Gemma 当前构建增加了后端分发代码和解码遍历，测得峰值约 10.06 MiB。
下文的约 9.80 MiB 是扩展前的历史构建结果。
长序列解码仍会随输出长度增加内存。

以下第 1–14 节保留 **Gemma 路径的详细说明与历史测量**。
其中的特殊 ID、解码规则和 SentencePiece 对比数据只适用于 Gemma。
Gemma 保留两套独立实现。默认程序使用优化版。原版路径作为独立 demo，供结果和资源占用对比。

| 项目 | 优化版 | 原版路径 |
|---|---|---|
| C++ 类 | `gemma::Tokenizer` | `gemma::reference::Tokenizer` |
| CMake 库目标 | `gemma_tokenizer` | `gemma_tokenizer_reference` |
| 可执行程序 | `gemma-tokenize` | `gemma-tokenize-reference` |
| 编码实现 | 专用 BPE 实现 | 原有 SentencePiece 编码封装 |
| 默认解码实现 | 紧凑词表上的兼容解码 | 原词表上的独立兼容解码 |
| 原生 SentencePiece 解码 | 无 | `decode_native()` / `--native-decode` |
| 运行时模型文件 | `tokenizer.compact` | `tokenizer.model`、`added_tokens.hex` |
| SentencePiece C++ 依赖 | 无 | 有 |
| 已测进程峰值 RSS | 约 9.8 MiB | 约 55.2 MiB |

两套实现不共享分词核心，也不互相调用。
对比脚本分别启动 C++ 进程。每个进程只加载一种实现。

## 1. 术语与适用范围

本文对同一对象使用同一术语。

| 术语 | 含义 |
|---|---|
| 编码（encode） | 把文本转换为 token ID 序列 |
| 解码（decode） | 把完整的 token ID 序列转换为文本 |
| token ID | 词表条目的整数编号 |
| 词表文本（piece） | 某个 token ID 对应的原始字符串 |
| added token | JSON 配置中的附加匹配条目；多数条目也位于基础词表中 |
| 特殊 token | JSON 中 `special=true` 的条目；不是全部 added tokens |
| BPE | 按模型分数反复合并相邻符号的编码算法 |
| 字节回退 | 用 `<0xXX>` 形式的 token 表示字符的 UTF-8 字节 |
| RSS | 一个进程当前驻留在物理内存中的数据量 |
| 紧凑模型 | 离线生成的 `tokenizer.compact` 文件 |
| 兼容解码 | 遵循本项目固定 Hugging Face JSON 解码规则的实现 |

优化版面向小端 Linux 平台。构建需要 C++17 编译器。
运行时使用 `mmap`、`open` 等系统接口。内存统计使用 Linux `/proc`。
本项目没有声明对所有操作系统的兼容性。

编码输入必须是有效 UTF-8，且最多为 **256 字节**。
256 字节不是 256 个字符。多数常用汉字占 3 字节。
显式长度接口支持内嵌 NUL。

解码输入是完整的 token ID 序列。解码没有 256 字节限制。
输出缓冲区会随文本长度增长。

## 2. 目录和依赖

主要文件如下：

```text
include/gemma_tokenizer.h               优化版公开接口
src/tokenizer.cpp                      优化版编码和解码实现
src/main.cpp                           优化版命令行程序
demo/reference/reference_tokenizer.h   原版路径的独立接口
demo/reference/reference_tokenizer.cpp 原版路径的独立实现
demo/reference/main.cpp                原版路径的独立命令行程序
demo/compare.py                        新旧实现的运行对比
scripts/prepare_models.py              下载、校验和准备模型
scripts/compact_model.py               生成紧凑模型
scripts/benchmark.py                   多轮编码性能测量
scripts/render_memory_docs.py          生成本文配图
tests/                                正确性与边界测试
results/                              已保存的测试和测量结果
docs/compact-format.md                 紧凑文件格式说明
docs/images/                          本文使用的 SVG 配图
```

依赖按用途区分：

| 用途 | 所需依赖 |
|---|---|
| 编译优化版 | C++17 编译器、CMake |
| 运行优化版 | 系统 C++ 运行库和 Linux 系统库 |
| 离线准备模型 | Python、`sentencepiece`、`protobuf` |
| Hugging Face 对照测试 | Python `tokenizers` |
| 编译原版 demo | SentencePiece C++ 开发库 |
| 运行原版 demo | SentencePiece C++ 运行库和系统运行库 |
| 重建文档配图 | Python `matplotlib`、中文字体 |

优化版运行时不需要 SentencePiece、Protobuf 或 Python。
文档绘图工具也不是生产依赖。
`requirements-dev.txt` 固定了模型准备和对照测试所用的 Python 包版本。

## 3. 准备并编译优化版

以下步骤从项目根目录执行。
如果已经有兼容的可执行程序和 `tokenizer.compact`，直接使用第 4 节的命令。

1. 安装编译工具。

   ```bash
   sudo apt-get install build-essential cmake python3 python3-venv
   ```

2. 创建 Python 环境。

   ```bash
   python3 -m venv .venv
   ```

3. 安装准备依赖。

   ```bash
   .venv/bin/pip install -r requirements-dev.txt
   ```

4. 准备模型文件。

   ```bash
   .venv/bin/python scripts/prepare_models.py
   ```

5. 配置 Release 构建。

   ```bash
   cmake -S . -B build-production -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_TESTING=OFF -DBUILD_REFERENCE_TOKENIZER=OFF
   ```

6. 编译程序。

   ```bash
   cmake --build build-production -j2
   ```

准备脚本下载固定 revision 的分词文件，并校验 SHA-256。
脚本不下载模型权重。
相同模型只需要准备一次，不需要在每次编码或解码之前转换。

| 准备后的文件 | 用途 |
|---|---|
| `models/tokenizer.model` | 原版路径使用的 SentencePiece 模型；也是离线转换的输入 |
| `models/tokenizer.json` | 固定的 Hugging Face 配置；用于准备和对照测试 |
| `models/added_tokens.hex` | 原版路径使用的附加 token 匹配表 |
| `models/tokenizer.compact` | 优化版运行时模型；约 6.76 MiB |
| `models/provenance.json` | 来源、revision、格式版本及哈希记录 |

编码和解码共用一个紧凑模型。
本次增加的解码功能兼容现有 v1 文件，不要求重新转换。

## 4. 编码和解码

### 4.1 编码文本

使用下列命令编码中文文本：

```bash
./build-production/gemma-tokenize --text '你好，世界！'
```

输出的 `ids` 为 `[2, 144626, 236900, 12811, 237354]`。
默认编码会添加 BOS，ID 为 `2`。
编码不会自动添加 EOS、聊天模板或 padding。

使用 `--no-bos` 禁止自动添加 BOS：

```bash
./build-production/gemma-tokenize --text 'Hello, world!' --no-bos
```

输入中显式出现的 `<bos>` 仍会作为 token 编码。
`--no-bos` 只控制自动添加的前缀。

省略 `--text` 时，程序从标准输入读取到 EOF：

```bash
printf 'Hello, world!' | ./build-production/gemma-tokenize
```

标准输入会保留换行和 NUL。
程序最多读取 257 字节，以检测输入是否越过 256 字节上限。
空输入默认编码为 `[2]`。禁止 BOS 后，空输入编码为空数组。

### 4.2 解码 ID 序列

使用下列命令解码 ID 序列：

```bash
./build-production/gemma-tokenize --decode '2,9259,236764,1902,236888'
```

输出 JSON 中的 `text` 为 `Hello, world!`。
ID 可以用逗号或空白分隔。
输入格式不是 JSON 数组，因此不包含方括号。

使用 `--keep-special-tokens` 保留特殊 token 文本：

```bash
./build-production/gemma-tokenize \
  --decode '2 9259 236764 1902 236888' --keep-special-tokens
```

此时输出文本为 `<bos>Hello, world!`。
默认解码只跳过固定 JSON 标为特殊 token 的 10 个条目。
其余 added tokens 会保留。

使用空字符串表示空 ID 序列：

```bash
./build-production/gemma-tokenize --decode ''
```

空 ID 序列解码为空字符串。
兼容解码的有效 ID 范围为 `0..262144`。
非法 ID 会导致错误；程序不会静默删除该 ID。
Hugging Face 会忽略未知的正 ID，因此无效 ID 的错误行为有所不同。

### 4.3 解码顺序与边界

兼容解码按下列顺序处理完整序列：

1. 根据选项过滤特殊 token。
2. 将每个词表文本中的 `▁` 转换为空格。
3. 将连续的 `<0xXX>` token 还原为字节组。
4. 将各段文本拼接为结果。

一个 UTF-8 字符可能跨多个字节 token。
如果完整字节组包含非法或不完整的 UTF-8，整组的每个字节都输出一个 `�`。
这符合固定版本的 [Hugging Face ByteFallback 规则](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/src/decoders/byte_fallback.rs)。

空格转换发生在字节回退之前。
因此，通过字节 token 还原出的字面 `▁` 不会再次转换为空格。
被过滤的特殊 token 不会切断相邻字节组。

逐 token 生成时，先收集完整 ID 序列，再调用解码接口。
不要把每个 ID 单独解码后的字符串直接拼接。
当前接口不提供跨调用保存状态的流式解码器。

`decode(encode(text))` 不保证逐字恢复原始输入。
默认过滤特殊 token 会删除对应文本。
原输入中的字面 `▁` 也可能归一为空格。

## 5. 命令行参数和输出

两个程序的通用参数如下：

| 参数 | 用途 | 默认值或限制 |
|---|---|---|
| `--model-dir DIR` | 指定模型目录 | `models`，相对于当前工作目录 |
| `--text TEXT` | 指定编码文本 | 有效 UTF-8，最多 256 字节 |
| `--no-bos` | 禁止自动添加 BOS | 仅用于编码 |
| `--decode IDS` | 指定解码 ID 序列 | 逗号或空白分隔 |
| `--keep-special-tokens` | 保留特殊 token 文本 | 仅用于兼容解码 |
| `--repeat N` | 首次操作后，重复执行 N 次 | `1..1000000`，默认 `1` |
| `--help` | 显示用法 | 不加载模型 |

`--decode` 不能与 `--text` 或 `--no-bos` 同时使用。
`--keep-special-tokens` 必须与 `--decode` 同时使用。
原版 demo 另有 `--native-decode`，见第 7 节。

成功时，程序向标准输出写入一个 JSON 对象，并返回退出码 `0`。
失败时，程序向标准错误写入 `error:` 信息，并返回非零退出码。

| JSON 字段 | 适用模式 | 含义 |
|---|---|---|
| `input_bytes` | 编码 | 输入 UTF-8 字节数 |
| `add_bos` | 编码 | 是否自动添加 BOS |
| `ids` | 编码 | 输出 ID 序列 |
| `tokens` | 编码 | 各 ID 的原始词表文本 |
| `text` | 解码 | 解码后的文本 |
| `output_bytes` | 解码 | 输出文本的 UTF-8 字节数 |
| `skip_special_tokens` | 解码 | 是否过滤特殊 token；原生模式为 `null` |
| `token_count` | 两者 | 编码输出或解码输入的 ID 数量 |
| `memory_kib` | 两者 | 加载前后、操作前后和进程峰值 RSS |
| `timing` | 两者 | 加载耗时、首次操作耗时和重复操作平均耗时 |
| `decoder` | 原版解码 | `huggingface_compatible` 或 `sentencepiece_native` |

`tokens` 不是解码文本。
其中可能含有 `▁` 或 `<0xXX>`，需要经过完整解码流程。

## 6. C++ 集成

包含优化版头文件，并链接 CMake 目标 `gemma_tokenizer`。
重复请求可以复用同一个 `Tokenizer` 实例。

```cpp
#include "gemma_tokenizer.h"
#include <iostream>

int main() {
    gemma::Tokenizer tokenizer("models");
    auto ids = tokenizer.encode("你好，世界！");
    auto text = tokenizer.decode(ids);
    auto raw = tokenizer.decode(ids, false);
    auto bos_piece = tokenizer.piece(2);
    std::cout << text << '\n';
}
```

| 接口 | 行为 |
|---|---|
| `Tokenizer(model_dir)` | 加载并校验紧凑模型 |
| `encode(input, add_bos=true)` | 编码最多 256 字节的有效 UTF-8 |
| `decode(ids, skip_special_tokens=true)` | 解码完整 ID 序列 |
| `piece(id)` | 查询原始词表文本 |

对包含 NUL 的输入，传入显式长度：

```cpp
const char input[] = {'a', '\0', 'b'};
auto ids = tokenizer.encode(std::string_view(input, sizeof(input)));
```

如果缓冲区还要保存结尾的 `\0`，为 256 字节文本分配至少 257 字节。

如果把项目放在 `third_party/gemma-tokenizer`，使用下列 CMake 配置：

```cmake
cmake_minimum_required(VERSION 3.18)
project(tokenizer_app LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_subdirectory(third_party/gemma-tokenizer)
add_executable(tokenizer_app main.cpp)
target_link_libraries(tokenizer_app PRIVATE gemma_tokenizer)
```

编码输入非法时，接口抛出 `std::invalid_argument`。
兼容解码或 `piece()` 收到非法 ID 时，接口抛出 `std::out_of_range`。
模型加载失败时，接口抛出 `std::runtime_error`。

## 7. 独立原版 demo

原版路径保存在 `demo/reference/`，具有独立的头文件、实现文件和命令行入口。
命名空间为 `gemma::reference`。
优化版库不会链接这个目标，也不会读取原版模型文件。

原始项目只有 `encode()` 和 `piece()`。
本 demo 保留了原有编码实现，并增加两种解码方式：

| 接口 | 实现与用途 |
|---|---|
| `decode(ids, skip_special_tokens)` | 从 SentencePiece 和 added-token 表读取文本，独立执行兼容解码；用于同规则对比 |
| `decode_native(ids)` | 直接调用 SentencePiece `Decode`；用于观察库的原生行为 |

兼容解码没有调用优化版接口，也没有加载紧凑模型。
新增兼容解码的性能不能描述为历史版本已有解码功能的性能。

### 7.1 编译原版 demo

1. 安装 SentencePiece 开发依赖。

   ```bash
   sudo apt-get install libsentencepiece-dev pkg-config
   ```

2. 配置包含原版 demo 的构建。

   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_REFERENCE_TOKENIZER=ON -DBUILD_TESTING=ON
   ```

3. 编译程序。

   ```bash
   cmake --build build -j2
   ```

`BUILD_REFERENCE_TOKENIZER` 默认关闭。
`BUILD_TESTING=ON` 额外生成测试驱动，不是运行 demo 的必要条件。

### 7.2 运行原版 demo

使用原版编码文本：

```bash
./build/gemma-tokenize-reference --text '你好，世界！'
```

使用原版词表执行兼容解码：

```bash
./build/gemma-tokenize-reference --decode '2,9259,236764,1902,236888'
```

使用 SentencePiece 原生解码：

```bash
./build/gemma-tokenize-reference --decode '335,493,336' --native-decode
```

`--native-decode` 必须与 `--decode` 同时使用。
原生模式不能与 `--keep-special-tokens` 同时使用。
该模式遵循 SentencePiece 自身的控制 token、未知 token 和字节错误规则。

原生解码只接受基础词表的 ID，即 `0..262143`。
它不能直接处理附加 ID `262144`。
原生调用失败时，C++ 封装抛出 `std::runtime_error`。

若需要在 C++ 中调用原版路径，包含 `reference_tokenizer.h`，并链接 `gemma_tokenizer_reference`：

```cpp
gemma::reference::Tokenizer reference("models");
auto ids = reference.encode("你好，世界！");
auto compatible_text = reference.decode(ids);
auto native_text = reference.decode_native(ids);
```

## 8. 运行新旧对比

使用下列命令比较编码结果、兼容解码结果及资源占用：

```bash
python3 demo/compare.py --text '你好 Gemma!' \
  --include-native --output results/demo-comparison.json
```

脚本分别启动优化版和原版 C++ 进程。
脚本先比较两套编码器输出的 ID，再把同一组 ID 送入两套兼容解码器。
两套兼容解码器收到的输入始终相同。
Python 启动器的内存不计入 C++ 进程 RSS。

对比表包括：

- 模型加载耗时，单位为毫秒。
- 重复编码或解码的平均耗时，单位为微秒。
- 模型加载后的 RSS，单位为 MiB。
- 包含加载阶段的峰值 RSS，单位为 MiB。

`Encode IDs equal` 和 `Decode text equal (HF-compatible)` 应为 `True`。
兼容路径结果不同会使脚本返回非零退出码。
`--include-native` 增加原生解码观察结果；原生规则差异不作为兼容路径失败。

仅比较解码时，指定 ID 序列：

```bash
python3 demo/compare.py --decode '335,493,336' --include-native --repeat 10
```

此示例有意展示规则差异：

| 路径 | 输出 | 原因 |
|---|---|---|
| 优化版兼容解码 | `���` | 字节组包含非法 UTF-8，因此整组逐字节替换 |
| 原版兼容解码 | `���` | 使用相同的 Hugging Face 规则 |
| SentencePiece 原生解码 | `a�b` | 使用 SentencePiece 的字节错误处理规则 |

差异来自解码规则，不是紧凑词表更改了 token ID。
如果原生解码不能接受某个 ID，对比报告会记录该模式的错误。

脚本还接受 `--build-dir`、`--model-dir`、`--no-bos`、`--keep-special-tokens` 和 `--repeat`。
`--text` 与 `--decode` 互斥。
`--keep-special-tokens` 只作用于兼容解码，不改变原生解码行为。

已保存的示例见 [正常输入对比](results/demo-comparison.json) 和 [原生规则差异](results/demo-native-difference.json)。

## 9. 内存优化如何实现

### 9.1 原来的内存用在哪里

原始 `tokenizer.model` 文件约为 **4.47 MiB**。
原版进程加载后的 RSS 约为 **55.1 MiB**。
文件大小表示序列化数据大小，不表示库加载后的内存大小。

SentencePiece 会保留模型对象，并建立词表查询和前缀匹配结构。
每个词条还需要对象字段、字符串元数据和索引记录。
分配器可能为各次分配增加管理信息与对齐空间。
项目封装层另有基于 `std::map` 的 added-token 匹配树。

基础词表含 **262,144** 个条目，因此每项的小额开销会累积。
原版哈希键可以引用现有词表字符串，不应把整个占用解释为“重复复制了全部文本”。
结构依据见 [SentencePiece 模型接口](https://github.com/google/sentencepiece/blob/v0.2.0/src/model_interface.h) 与 [索引初始化](https://github.com/google/sentencepiece/blob/v0.2.0/src/model_interface.cc)。

![新旧模型加载与运行流程](docs/images/memory-flow.svg)

### 9.2 改变数据表示

优化保留词表文本、token ID 和原始 float32 分数。
优化改变的是这些数据的存储方式和访问方式。

| 原来的表示 | 优化后的表示 | 省下的开销 |
|---|---|---|
| 模型对象中的逐项文本和元数据 | 一个连续字符串池，加偏移数组 | 减少逐项字符串对象及独立分配 |
| 通用词表哈希索引 | 32 位 ID 哈希槽 | 减少每个槽的通用键值结构 |
| 带对象字段的词条分数和类型 | float32 分数数组、单字节类型数组 | 保留数值，减少对象布局开销 |
| `std::map` 匹配树 | 连续节点数组和边数组 | 减少树节点、指针及分配器开销 |
| 启动时解析模型并建立索引 | 离线写好数据和索引 | 减少启动阶段的对象构造和临时内存 |
| 通用编码工作区 | 按输入上限分配的有界数组 | 限制单次编码的临时内存 |

哈希槽只保存 ID。查找时，程序通过 ID 读取文本偏移，并比较完整字节串。
哈希冲突通过探测和文本比较处理，不会因为哈希值相同而返回错误 ID。

离线编译器生成完整索引。
运行时用只读 `mmap` 映射这些结构，直接读取数据。
运行时不会再把文件展开成一套 Protobuf 对象和通用词表容器。

### 9.3 紧凑文件的实际组成

当前文件共有 **7,084,406 字节，即 6.756 MiB**。
下表来自实际文件字段，不是估算。

| 数据 | 字节数 | 约占 MiB |
|---|---:|---:|
| 词表文本池，包含额外 ID `262144` | 2,316,374 | 2.209 |
| ID 到文本的偏移数组 | 1,048,584 | 1.000 |
| 原始 float32 分数数组 | 1,048,580 | 1.000 |
| token 类型数组 | 262,145 | 0.250 |
| 524,288 个 32 位哈希槽 | 2,097,152 | 2.000 |
| 匹配树节点和边 | 311,440 | 0.297 |
| 文件头与对齐填充 | 131 | 小于 0.001 |
| **合计** | **7,084,406** | **6.756** |

紧凑文件包含预生成索引，所以它比原始序列化模型文件更大。
本次优化的目标是降低运行时内存，不是缩小下载文件。
格式细节见 [紧凑文件说明](docs/compact-format.md)。

### 9.4 验证收益来自真实的内存减少

![进程峰值 RSS 对比和紧凑文件组成](docs/images/memory-comparison.svg)

图 A 展示整个进程的峰值 RSS。原版约为 **55.16 MiB**，优化版约为 **9.80 MiB**。
下降幅度约为 **82.2%**。
图 B 展示紧凑文件布局，不能把它当作原版堆分配统计。

加载时，CRC 校验会读取全部映射页面。
因此，RSS 收益不依赖“尚未访问大部分词表”的测量条件。
完整词表测试还会遍历每个 token，并编码对应文本。
该测试记录的优化版峰值约为 **9.79 MiB**。

编码工作区按 256 字节输入上限分配。
空格归一化后的缓冲区最多为 768 字节。
解码直接使用已有词表，并把临时字节组暂存在输出字符串中。
长序列解码会增加输出内存，因此 9.8 MiB 不是任意解码长度下的固定上限。

目前没有原版库的逐项堆分配分析。
不能把全部 RSS 差额精确归因于某一个容器。
可以确认的收益是：紧凑表示避免了通用运行时模型展开，并显著降低了进程 RSS。

## 10. 性能数据与测量口径

[编码性能报告](results/benchmark.json) 使用 Linux aarch64、GCC 13.3.0 和 Release 构建。
原版 SentencePiece C++ 库版本为 `0.2.0`。

每个编码样本恰好为 256 字节。
每个独立进程加载一次模型，首次编码后再重复 10,000 次。
测量共执行五轮，并交替两套实现的执行顺序。
下表使用五轮耗时中位数和五轮最大峰值 RSS。

| 输入 | 原版峰值 RSS | 优化版峰值 RSS | 原版平均编码耗时中位数 | 优化版平均编码耗时中位数 | 加速比 |
|---|---:|---:|---:|---:|---:|
| 英文 | 55.16 MiB | 9.80 MiB | 73.62 μs | 30.72 μs | 2.40× |
| 中文 | 55.15 MiB | 9.79 MiB | 34.32 μs | 4.43 μs | 7.75× |
| 中英混合 | 55.16 MiB | 9.80 MiB | 54.77 μs | 16.11 μs | 3.40× |

原版加载耗时约为 123–125 ms。优化版约为 18 ms。
新旧 demo 的单次对比报告用于观察指定输入，不等同于五轮基准报告。
优化版短序列解码测量另见 [解码报告](results/decode-benchmark.json)。

重新测量编码性能：

```bash
python3 scripts/benchmark.py --reference build/gemma-tokenize-reference
```

脚本会更新 `results/benchmark.json`。
报告中的 `runs` 保存原始结果，`summary` 保存统计结果。
`vocabulary_sweep` 保存完整词表遍历结果。
`acceptance` 记录 15 MiB 内存门槛和 1.2 倍编码耗时门槛是否通过。

内存字段的含义如下：

| 字段 | 测量时点 |
|---|---|
| `before_load` | 加载模型之前 |
| `after_load` | 完成模型加载和校验之后 |
| `after_first_encode` / `after_first_decode` | 首次操作之后 |
| `after_repeated_encode` / `after_repeated_decode` | 重复操作之后 |
| `peak_rss` | 截至测量时的进程峰值，包含加载阶段 |

CLI 的 RSS 来自 `/proc/self/statm`，峰值来自 `/proc/self/status` 的 `VmHWM`。
完整词表测试读取 `/proc/self/status`，取各阶段 RSS 与峰值计数的最大值。
CLI 在生成输出 JSON 之前记录内存。

RSS 包括系统运行库、共享库和文件映射。
RSS 不是精确的堆分配量，也不是模型文件大小。
硬件、编译器、分配器和操作系统变化都可能改变结果。

## 11. 验证与复现

先按第 7 节构建原版 demo 和测试目标。
再执行所需测试。

| 命令 | 检查内容 |
|---|---|
| `.venv/bin/python tests/compare.py` | 优化版编码和 CLI 回归 |
| `.venv/bin/python tests/compare.py build/tokenizer-reference-driver` | 原版编码和 CLI 回归 |
| `.venv/bin/python tests/extended.py` | 完整词表和大规模三方编码对照 |
| `.venv/bin/python tests/decode_compare.py` | 优化版完整解码对照 |
| `.venv/bin/python tests/decode_compare.py --driver build/tokenizer-reference-decode-driver --cli build/gemma-tokenize-reference` | 原版兼容解码对照 |
| `.venv/bin/python tests/corrupt_models.py` | 缺失、损坏和不支持的紧凑模型 |
| `python3 tests/reference_demo.py` | 模型文件隔离、库依赖、原生解码和对比脚本 |
| `./build/tokenizer-runtime-test models` | 三轮完整词表访问与加载、销毁 |

已通过的检查包括：

- 编码回归：14,066 组对照和 7 类非法输入。
- 扩展编码：1,013,232 组结果及全部 262,145 个词表文本/ID 映射。
- 兼容解码：每套实现各 681,436 组有效序列和 12 组非法 ID 请求。
- 紧凑模型加载：24 类缺失、损坏或不支持的文件。
- 独立 demo：模型文件隔离、动态链接依赖及原生与兼容解码模式。

执行 ASan/UBSan 检查时，使用独立构建目录：

```bash
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTING=ON -DBUILD_REFERENCE_TOKENIZER=OFF \
  -DCMAKE_CXX_FLAGS_DEBUG='-O1 -g' \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build build-sanitize -j2
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1
.venv/bin/python tests/compare.py build-sanitize/tokenizer-test-driver
.venv/bin/python tests/decode_compare.py --build-dir build-sanitize --quick
.venv/bin/python tests/corrupt_models.py --build-dir build-sanitize
./build-sanitize/tokenizer-runtime-test models
```

检测器构建保留调试信息，并使用 `-O1` 限制测试耗时。
完整词表的检测器测试可能较慢。
性能和内存验收使用 Release 构建，不使用检测器构建。

测试记录见 [验证报告](results/validation.txt)。
这些检查提供一致性证据，不是对所有可能输入的形式化等价证明。

## 12. 部署

### 12.1 部署优化版

1. 将目标架构的 `gemma-tokenize` 复制到部署目录。
2. 将 `tokenizer.compact` 复制到模型目录。
3. 确保目标系统有对应的 C++ 系统运行库。
4. 通过 `--model-dir` 指定模型目录。

部署目录示例：

```text
app/
├── gemma-tokenize
└── models/
    └── tokenizer.compact
```

切换处理器架构时，重新编译 C++ 程序。
当前紧凑文件可在支持的小端 Linux 平台间复用。

更新运行中的模型时，使用原子文件替换。
不要截断正在被进程映射的模型文件。

### 12.2 部署原版 demo

原版 demo 需要下列文件与依赖：

```text
app/
├── gemma-tokenize-reference
└── models/
    ├── tokenizer.model
    └── added_tokens.hex
```

目标系统还需要兼容的 SentencePiece C++ 运行库。
原版 demo 不需要 `tokenizer.compact`。

`models/` 已被 Git 忽略。
新检出的项目需要执行模型准备，或者接收部署方提供的模型文件。

## 13. 常见问题

| 现象 | 原因或检查项 | 处理方法 |
|---|---|---|
| `cannot open tokenizer.compact` | 缺少紧凑模型，或目录不正确 | 执行准备脚本，或修正 `--model-dir` |
| `invalid or unsupported tokenizer.compact` | 文件损坏、格式不支持或内容不符合要求 | 从已校验的固定源文件重新生成 |
| `input exceeds 256 bytes` | 编码输入超过上限 | 使用不超过上限的输入；分段会改变上下文边界和可能的 token 合并 |
| `input is not valid UTF-8` | 输入为其他编码或包含非法字节 | 先转换成有效 UTF-8 |
| `invalid token ID` | ID 为负数或超出兼容词表范围 | 检查 ID 来源和词表版本 |
| 原生解码拒绝 `262144` | 该 ID 不在 SentencePiece 基础词表中 | 对这个 added token 使用兼容解码 |
| 原生解码与兼容解码文本不同 | 特殊 token 或字节错误规则不同 | 根据第 8 节区分规则差异与实现错误 |
| 编译原版时找不到 SentencePiece | 未安装开发库 | 安装 `libsentencepiece-dev` |
| 解码长文本时内存增加 | 输出字符串随长度增长 | 根据实际输出长度规划内存 |
| 新旧对比脚本找不到程序 | 未构建原版目标，或构建目录不同 | 启用 `BUILD_REFERENCE_TOKENIZER`，或指定 `--build-dir` |

字节回退不代表编码接口允许非法 UTF-8。
编码接口会先验证完整输入，再执行分词。

## 14. 配图、来源和编写方法

本文包含两张 SVG 图。图中文字已转换为路径，阅读时不依赖本机中文字体。
图中的 RSS 来自已有基准报告；文件组成来自实际紧凑文件。

如需重新生成配图，安装绘图依赖后执行绘图脚本：

```bash
sudo apt-get install fonts-noto-cjk
.venv/bin/pip install matplotlib==3.11.2
.venv/bin/python scripts/render_memory_docs.py
```

脚本更新 `docs/images/` 中的 SVG，并把 PNG 预览写入 `build/docs-preview/`。
绘图依赖只用于文档维护。

模型来源与校验信息如下：

- 官方模型：[Google Gemma 3 270M IT](https://huggingface.co/google/gemma-3-270m-it)。访问官方文件需要相应权限和许可。
- 准备脚本使用的公开转换仓库：[ONNX Community 固定 revision](https://huggingface.co/onnx-community/gemma-3-270m-it-ONNX/tree/2dbbfdb1b59bd034eb959428c6a7da9dd7ea27f0)。
- 源文件 SHA-256 定义在 `scripts/prepare_models.py` 中；本地来源记录位于 `models/provenance.json`。
- 已记录的官方 revision 为 `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`。其 `tokenizer.model` 与转换仓库具有相同的 LFS 指针 Git 对象。
- 相同的 LFS 指针 Git 对象为 `14f810a829755bae3fafd6f97096dbd2eac556bd`。
- 对照基准是固定的转换版 JSON。它不是与官方受限 JSON 逐字节相同的文件。

分词文件的使用应遵守原模型仓库的许可。

本文先按 [ASD-STE100 第 9 版的写作规则](https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf)组织英文原稿，再翻译成中文。
原稿采用短句、单句单项指令、主动语态和统一技术术语。
中文保留相同的操作顺序和术语对应关系。
ASD-STE100 的英文词数与词性规则适用于英文原稿；最终交付版本为中文。
