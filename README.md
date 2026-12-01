# MapPiece

MapPiece 是一个面向小端 Linux 的 C++17 分词器，为 Gemma 3 270M、Qwen3-0.6B 和 Qwen3.5-0.8B 提供文本编码和解码。三个模型共用一套 API，各自保留原词表的 token ID。

名字里的 **Map** 来自 `mmap`，**Piece** 是词表片段。MapPiece 离线把词表和查询索引写进一个紧凑文件。运行时只读映射所选模型，直接在文件里查规则、取片段，省去了在堆上重建整份词表的开销。部署只需 C++ 程序和一个 `tokenizer.compact`。

## 看一次真实的分词

Qwen3-0.6B 怎样切分 `bandana`？动画中每个框是一枚当前 token，框里的数字是它的 ID。**两个框之间的数字**是这对片段的合并优先级（rank）。第一轮有两处 `a + n` 的 rank 都是 20，因此先选左边的一处。

![Qwen3-0.6B 对 bandana 的五次合并。相同 rank 先选左边，最后 band 和 ana 之间没有规则，输出 ID 7053 和 3362。](docs/images/bandana-bpe.gif)

上半部是每次请求的工作区，下半部是映射文件中的四条实际规则。每合并一对，C++ 只需查询新片段左右两侧的候选。五轮之后剩下 `band | ana`，表里没有这对片段的规则，于是输出 `[7053, 3362]`。Gemma 的 BPE 使用原始分数，分数高的先合并。

<details>
<summary>逐步阅读这五次合并</summary>

| 合并前的片段 | 选中的规则 | rank |
|---|---|---:|
| `b · a · n · d · a · n · a` | 左边的 `a + n → an` | 20 |
| `b · an · d · a · n · a` | 右边的 `a + n → an` | 20 |
| `b · an · d · an · a` | `an + d → and` | 181 |
| `b · and · an · a` | `an + a → ana` | 3106 |
| `b · and · ana` | `b + and → band` | 6797 |

</details>

## 在本机跑同一个例子

需要 CMake 3.18+、C++17 编译器和带 `venv` 的 Python（已验证 3.12）。首次准备需要联网下载固定版本的分词文件和 Unicode 数据，脚本会校验 SHA-256。模型权重不参与此过程。

```bash
git clone https://github.com/chamsechan/mappiece-tokenzier.git
cd mappiece-tokenzier
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/prepare_models.py --model qwen3-0.6b
```

用生产 CLI 编码，再用同一个模型解码。两个命令都输出 JSON。

```bash
./build/compact-tokenize --model-dir models/qwen3-0.6b --text 'bandana'
./build/compact-tokenize --model-dir models/qwen3-0.6b --decode '7053,3362'
```

编码结果包含 `"tokens": ["band", "ana"]` 和 `"ids": [7053, 3362]`。解码结果包含 `"text": "bandana"`。换一个词，可以在终端查看每轮怎样选，再和 C++ 的最终 ID 核对。

```bash
python3 demo/trace_bpe.py bandana
python3 demo/trace_bpe.py cocoa
```

要和独立参考实现比较，可以输入中文、空格或组合字符。下面这条命令在两个进程里分别编码，把同一组 ID 交给两边解码，并打印一致性结果、耗时和内存。

```bash
.venv/bin/python demo/compare.py --model-dir models/qwen3-0.6b --text '你好，世界！'
```

[更多 demo 与动图的生成方法](demo/README.md)

## 模型与适用范围

| 模型 | 准备参数 `--model` | 运行参数 `--model-dir` | 紧凑文件 | 实测进程峰值 RSS |
|---|---|---|---:|---:|
| Gemma 3 270M | `gemma3-270m` | `models` | 6.76 MiB | 10.06 MiB |
| Qwen3-0.6B | `qwen3-0.6b` | `models/qwen3-0.6b` | 5.31 MiB | 8.41 MiB |
| Qwen3.5-0.8B | `qwen3.5-0.8b` | `models/qwen3.5-0.8b` | 7.61 MiB | 10.70 MiB |

RSS 来自 Linux aarch64 Release 构建，包含模型加载校验及三轮完整词表遍历。文件大小指磁盘上的紧凑文件，RSS 指整个进程的驻留内存。[测量方法与原始记录](docs/multi-model.zh.md)

- 编码每次接受最多 **256 字节**的有效 UTF-8。解码接受完整 ID 序列，输出可以超过 256 字节。
- Gemma 默认添加 BOS。两个 Qwen 模型执行 NFC 归一化，默认不加 BOS。解码默认过滤特殊 token，所以编码后再解码有时会改变输入文本。
- Qwen3.5 支持文本和文本中的特殊 token。聊天模板以及图像、视频预处理由调用方处理。

## 在 C++ 中使用

将仓库放在 `third_party/mappiece-tokenizer`，在已有的 C++17 CMake 项目中链接 `compact_tokenizer`。模型目录传给构造函数，同一实例可以处理多次请求。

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

修改编码、解码或紧凑格式时，请在 PR 中注明受影响的模型，并附上可复现的输入、预期 ID 或解码文本。以下命令运行 GitHub Actions 使用的三模型对照检查。

```bash
.venv/bin/python scripts/prepare_models.py --model all
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j2
.venv/bin/python tests/compare.py
.venv/bin/python tests/decode_compare.py --quick
.venv/bin/python tests/qwen_compare.py --quick
```

- 集成、部署、边界条件和完整差分测试见[三模型指南](docs/multi-model.zh.md)。
- Gemma 的历史基准、内存优化过程和独立 SentencePiece demo 见[Gemma 指南](docs/gemma-guide.zh.md)。
- 二进制布局、查表规则和加载校验见 [Gemma 格式](docs/compact-format.md) 和 [Qwen 格式](docs/qwen-compact-format.md)。

## 许可证

项目自有代码及文档采用 [MIT 许可证](LICENSE)。下载的分词文件及其衍生数据遵循相应模型的条款。模型来源见 [Gemma](https://huggingface.co/google/gemma-3-270m-it)、[Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) 和 [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B)。Unicode 数据的许可随仓库提供。[Unicode 许可证](docs/UNICODE-LICENSE.txt)
