# 三模型使用与验证指南

本项目支持 Gemma 3 270M、Qwen3-0.6B 和 Qwen3.5-0.8B。
每个模型保留各自的原始 token ID。
加载器根据 `tokenizer.compact` 的文件头选择后端。
一个实例只映射所选模型，不同时加载三个词表。

## 1. 支持范围

| 项目 | Gemma 3 270M | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---|---|
| 基础词表条目数 | 262,144 | 151,643 | 248,044 |
| 包含附加 ID 的总数 | 262,145 | 151,669 | 248,070 |
| 分词算法 | SentencePiece BPE | ByteLevel BPE | ByteLevel BPE |
| 合并依据 | 原始 float32 分数 | 151,387 条合并规则的 rank | 247,587 条合并规则的 rank |
| Unicode 归一化 | Identity | NFC | NFC |
| 预切分 | 原有 SentencePiece 规则 | 固定 Unicode 正则的等价实现 | 固定 Unicode 正则的等价实现，包含组合标记处理 |
| 默认自动添加 BOS | 是，ID 为 2 | 否 | 否 |
| 解码规则 | Replace → ByteFallback → Fuse | ByteLevel | ByteLevel |
| 紧凑模型大小 | 6.756 MiB | 5.310 MiB | 7.606 MiB |
| 当前三轮词表遍历峰值 RSS | 10.06 MiB | 8.41 MiB | 10.70 MiB |
| 运行时第三方分词库 | 不需要 | 不需要 | 不需要 |

三个模型都接受最多 256 字节的有效 UTF-8 编码输入。
显式长度接口支持 NUL。
解码接受完整 ID 序列，没有 256 字节上限。
输出内存随序列长度增长。
非法 UTF-8 输入、负数 ID 和越界 ID 会导致异常。
有效 ID 范围依据 tokenizer 词表，不依据神经网络的 embedding 表大小。
HF 会忽略未知的正 ID；本项目对这些无效 ID 使用严格报错行为。
接口不提供跨调用保存状态的流式解码器。

Qwen3.5 支持范围是文本分词及文本中的特殊 token。
本项目不执行图像、视频预处理，也不加载神经网络权重。
三个模型都不自动应用聊天模板。
如果任务需要聊天模板，调用方应先使用对应模型的模板生成输入文本。

## 2. 一次准备三个模型

从项目根目录执行以下步骤。
如果已有可用的 Python 环境，可以跳过创建环境的步骤。

1. 创建准备环境。

   ```bash
   python3 -m venv .venv
   ```

2. 安装固定版本的依赖。

   ```bash
   .venv/bin/pip install -r requirements-dev.txt
   ```

3. 准备三个模型。

   ```bash
   .venv/bin/python scripts/prepare_models.py --model all
   ```

4. 配置生产构建。

   ```bash
   cmake -S . -B build-production -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_TESTING=OFF -DBUILD_REFERENCE_TOKENIZER=OFF
   ```

5. 编译程序。

   ```bash
   cmake --build build-production -j2
   ```

准备脚本校验源文件 SHA-256，并生成运行时文件。
Qwen 的 Unicode 表还需要通过固定哈希校验。
相同模型只需准备一次，不需要每次使用时转换。
原有 Gemma 第 1 版紧凑文件可以继续使用。

只准备一个模型时，将 `all` 替换为下列名称之一：

- `gemma3-270m`
- `qwen3-0.6b`
- `qwen3.5-0.8b`

不指定 `--model` 时仍只准备 Gemma，以保留原有脚本行为。

准备后的目录如下：

```text
models/
├── tokenizer.compact                  Gemma
├── tokenizer.json
├── tokenizer.model
├── added_tokens.hex
├── provenance.json
├── qwen3-0.6b/
│   ├── tokenizer.compact
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── provenance.json
├── qwen3.5-0.8b/
│   ├── tokenizer.compact
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── provenance.json
└── unicode/
    └── UnicodeData-9.0.0.txt           仅用于离线准备
```

准备 Qwen 需要 Python `tokenizers==0.23.3`。
该包只用于离线生成与参考测试。
生产程序不依赖 Python、SentencePiece、Protobuf、ICU 或正则库。
生产平台要求仍为 C++17 和小端 Linux。

## 3. 编码和解码

使用相同程序，通过目录选择模型：

```bash
./build-production/compact-tokenize --model-dir models --text '你好，世界！'
./build-production/compact-tokenize --model-dir models/qwen3-0.6b --text '你好，世界！'
./build-production/compact-tokenize --model-dir models/qwen3.5-0.8b --text '你好，世界！'
```

输出 JSON 的 `model` 字段报告实际模型。
`ids` 是对应模型的原始 ID 序列。
不同模型对相同文本可以产生不同的 ID。
一致性要求是同一模型优化前后的完整序列一致。

解码时使用产生这些 ID 的同一个模型目录：

```bash
./build-production/compact-tokenize --model-dir models/qwen3-0.6b \
  --decode '108386,3958,0'
./build-production/compact-tokenize --model-dir models/qwen3.5-0.8b \
  --decode '109266,3825,0'
```

两个例子都输出 `你好 é!`。
不要跨模型复用 ID 序列。

默认解码过滤 `special=true` 的 token。
使用 `--keep-special-tokens` 保留这些 token。
Qwen 的 `<think>`、`<tool_call>` 等条目是 `special=false`，默认也会保留。

`--no-bos` 仅改变 Gemma 的自动前缀。
Qwen 默认不添加 BOS，传入该选项后仍不添加。
JSON 中的 `add_bos` 表示实际是否自动添加 BOS。
输入中显式写出的特殊 token 仍按模型规则匹配。

NFC 会将 `e` 加组合重音归一为 `é`。
因此，编码后解码不一定恢复输入的原始字节。
这来自模型原有归一化规则。

原来的 `gemma-tokenize` 可执行程序仍保留，并且也可以通过模型目录选择后端。

## 4. C++ 集成

使用中性的公开头文件和 CMake 目标：

```cpp
#include "compact_tokenizer.h"
#include <iostream>

int main() {
    compact::Tokenizer tokenizer("models/qwen3-0.6b");
    auto ids = tokenizer.encode("你好，世界！");
    auto text = tokenizer.decode(ids);
    std::cout << tokenizer.model_name() << '\n';
    std::cout << tokenizer.vocab_size() << '\n';
    std::cout << text << '\n';
}
```

```cmake
add_subdirectory(third_party/mappiece-tokenizer)
add_executable(my_app main.cpp)
target_compile_features(my_app PRIVATE cxx_std_17)
target_link_libraries(my_app PRIVATE compact_tokenizer)
```

`gemma::Tokenizer`、`gemma_tokenizer.h` 和 `gemma_tokenizer` 目标仍可使用。
`compact::Tokenizer` 是兼容别名，三者具有相同实现。

为保持原调用代码可用，`encode(input, add_bos=true)` 的参数名没有改变。
Gemma 根据该参数添加 BOS。
Qwen 对两个参数值都不添加前缀，与固定官方 postprocessor 一致。

`model_name()` 返回所选模型名称。
`vocab_size()` 返回包含 added tokens 的总 ID 数。
`piece(id)` 返回原始词表表示，不是独立解码后的文本。
同一个实例可以用于多次编码和解码。

## 5. Qwen 的内存优化过程

Qwen 沿用紧凑存储方法，但使用独立的分词规则。

| 原始运行时结构 | 离线生成的紧凑结构 | 运行时操作 |
|---|---|---|
| JSON 词表与逐项字符串 | 原始字节池和 ID 偏移数组 | 直接读取映射区 |
| ByteLevel 字符表示 | 每个词条实际表示的原始字节 | 编码直接使用字节；`piece()` 按需恢复表示 |
| 合并规则字典 | 左 ID、右 ID、结果 ID 三元组 | 数组位置保留 rank |
| 通用合并查询表 | 只保存 rank + 1 的整数哈希槽 | 完整比较左右 ID，处理哈希冲突 |
| 通用归一化对象 | 分解、组合、组合类别数据表 | 二分查找与 Hangul 公式 |
| Unicode 正则引擎 | 字符类别区间与固定规则实现 | 按原有分支顺序和贪婪规则预切分 |

每个 Qwen 模型的 Unicode 表共 69,952 字节。
它们直接位于映射文件中，不展开为运行时字典。
合并表保持全部原始规则，不删除低频词条。
运行时不建立完整词表容器，也不保留 BPE 结果缓存。

加载时会遍历整个映射区计算 CRC。
因此，内存收益不依赖“尚未访问大部分词表”。
单次编码的工作区由输入上限和 NFC 后的实际长度决定。
完整序列解码的输出可以继续增长。

格式、算法及 Unicode 版本说明见 [Qwen 紧凑格式](qwen-compact-format.md)。

## 6. 独立参考实现和测量

Gemma 继续使用独立的 SentencePiece C++ demo。
Qwen 使用 `demo/hf_reference.py`，在独立进程中加载官方 `tokenizer.json`。
Qwen 参考路径不读取紧凑文件，也不调用优化版后端。

先构建测试目标：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j2
```

运行 Qwen 对比：

```bash
python3 demo/compare.py --model-dir models/qwen3-0.6b --text '你好 é!'
python3 demo/compare.py --model-dir models/qwen3.5-0.8b --text '你好 é!'
```

脚本比较编码 ID，再把同一组 ID 交给两个解码器。
`Encode IDs equal` 和 `Decode text equal (HF-compatible)` 应为 `True`。
`--include-native` 只用于 Gemma，不适用于 Qwen。

Qwen 参考程序的 RSS 包含 Python 和 Rust 运行时。
报告同时记录加载前、加载后的 RSS，并单独显示加载增量。
不能把两个进程的全部 RSS 差额视为纯词表结构开销。
参考耗时也包含 Python 绑定和 ID 转换成本，不等于独立 Rust 内核耗时。

执行五轮测量：

```bash
python3 scripts/benchmark_qwen.py
```

每个英文、中文、混合样本都是 256 字节。
每轮分别启动新进程，交替执行两种实现。
首次编码后再重复 10,000 次。
报告另含三轮完整词表访问后的峰值。
结果保存到 [Qwen 性能报告](../results/qwen-benchmark.json)。

当前测量汇总如下：

| 模型 | 优化版峰值 RSS，含词表遍历 | HF 参考加载后 RSS | HF 参考进程峰值 RSS，含加载 | 优化版加载 RSS 增量 | HF 参考加载 RSS 增量 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 8.41 MiB | 98.00 MiB | 140.71 MiB | 5.32 MiB | 81.82 MiB |
| Qwen3.5-0.8B | 10.70 MiB | 121.22 MiB | 133.39 MiB | 7.61 MiB | 105.04 MiB |

加载值和加载增量使用五轮中位数；峰值取最大值。
参考峰值在 CLI 测量结束时读取，包含加载阶段，并非专门的加载阶段采样。
三个样本之间的加载中位数有少量波动，上表使用其中的最大值。
Gemma 当前构建的遍历结果另见 [Gemma 运行时记录](../results/gemma-multi-backend-runtime.json)。

![三个模型的文件与进程内存](images/three-model-memory.svg)

图中的进程峰值均来自三轮完整词表编码、解码和实例销毁。
Gemma 在当前构建中为 10.06 MiB；[Gemma 指南](gemma-guide.zh.md)的 9.80 MiB 是旧构建的历史结果。

重建此图时，先安装[Gemma 指南第 14 节](gemma-guide.zh.md)所列的绘图依赖，再执行：

```bash
.venv/bin/python scripts/render_multimodel_docs.py
```

## 7. 正确性与边界验证

运行完整对照测试：

```bash
.venv/bin/python tests/qwen_compare.py --output results/qwen-validation.json
.venv/bin/python tests/qwen_assets.py
python3 tests/qwen_demo.py
```

完整对照包含：

- 所有 Unicode 标量值的单字符编码。
- Unicode 类别区间两侧的上下文切分。
- 完整词表文本与 ID 映射。
- 词表可还原文本的编码。
- 规范分解、组合重排、Hangul 和组合排除。
- added tokens、特殊 token、NUL、空白与多语随机输入。
- 所有单 ID 和所有双字节组合的解码。
- 非法与不完整 UTF-8 字节序列的解码。
- 模型文件隔离、损坏文件拒绝、CLI 错误与动态库依赖。

| 模型 | 编码请求，含非法输入 | 完整词表映射 | 解码请求，含非法 ID |
|---|---:|---:|---:|
| Qwen3-0.6B | 1,310,578 | 151,669 | 454,574 |
| Qwen3.5-0.8B | 1,407,483 | 248,070 | 647,376 |

上述测试已通过。
两个模型还分别通过了 40 类缺失或损坏文件检查。
报告见 [完整对照记录](../results/qwen-validation.json)。

运行 ASan/UBSan 时，先按[Gemma 指南第 11 节](gemma-guide.zh.md)的检测器配置构建 `build-sanitize`，再执行：

```bash
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  .venv/bin/python tests/qwen_compare.py --build-dir build-sanitize --quick
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  .venv/bin/python tests/qwen_assets.py --build-dir build-sanitize
```

每个模型的检测器测试包含 33,811 条编码请求和 2,704 条解码请求。
这些测试已通过，未报告内存或未定义行为错误。
检测器结果见 [检测器记录](../results/qwen-sanitizer-validation.json)。

一致性基准固定为指定源文件和 `tokenizers==0.23.3`。
这些结果是测试证据，不是对所有输入的形式化等价证明。

## 8. 部署与来源

1. 复制目标架构的 `compact-tokenize` 程序。
2. 复制所选模型的 `tokenizer.compact`。
3. 用 `--model-dir` 指定模型目录。

不同模型应保存在不同目录。
生产运行不需要源 JSON、Python 环境或 Unicode 文本数据文件。
保留 `provenance.json` 作为部署记录。
分发 Unicode 数据时一并保留 [Unicode 许可](UNICODE-LICENSE.txt)。

模型文件更新应使用原子替换。
不要截断正在被运行进程映射的文件。

固定模型来源如下：

- [Qwen3-0.6B，revision c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
- [Qwen3.5-0.8B，revision 2fc0636](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
- [Hugging Face ByteLevel 编码与解码规则](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/src/pre_tokenizers/byte_level.rs)
- [Unicode 归一化算法](https://www.unicode.org/reports/tr15/)

本指南先按 ASD-STE100 的短句、单项指令和术语一致性规则起草英文，再翻译为中文。
