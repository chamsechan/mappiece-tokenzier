# MapPiece 演示

以下命令从仓库根目录执行。构建 CLI 并准备 Qwen3-0.6B 模型的步骤见[快速开始](../README.md#快速开始)。

## BPE 合并轨迹

```bash
python3 demo/trace_bpe.py bandana
```

```text
b | a | n | d | a | n | a  ->  a + n  (rank 20)
b | an | d | a | n | a  ->  a + n  (rank 20)
b | an | d | an | a  ->  an + d  (rank 181)
b | and | an | a  ->  an + a  (rank 3106)
b | and | ana  ->  b + and  (rank 6797)
band | ana  ->  stop
IDs verified with compact-tokenize: [7053, 3362]
```

轨迹脚本接受 1–256 个 ASCII 字母组成的单词，对应 Qwen3 的单个预切分片段。脚本按源 JSON 中的 rank 重放合并，并与 C++ CLI 核对最终 ID。默认 CLI 路径为 `build/compact-tokenize`，可通过 `--cli` 指定。

## 参考实现对照

Qwen 以固定版本的 Hugging Face `tokenizers` 为参考实现。`--text` 比较编码 ID 和解码文本，`--decode` 仅比较指定 ID 的解码结果。

```bash
.venv/bin/python demo/compare.py --model-dir models/qwen3-0.6b --text '你好，世界！'
.venv/bin/python demo/compare.py --model-dir models/qwen3-0.6b --decode '7053,3362'
```

结果不一致时，脚本返回非零退出码。`--output report.json` 保存完整测量数据。Qwen 参考进程的 RSS 包含 Python 解释器，耗时包含绑定开销。

Gemma 使用独立的 SentencePiece C++ 参考程序。在 Debian / Ubuntu 上需先安装 `libsentencepiece-dev`。

```bash
.venv/bin/python scripts/prepare_models.py --model gemma3-270m
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_REFERENCE_TOKENIZER=ON
cmake --build build -j2
.venv/bin/python demo/compare.py --model-dir models --text '你好，世界！'
```

## 生成原理动图

在 Debian / Ubuntu 上安装绘图依赖后运行生成脚本。

```bash
sudo apt-get install python3-pil fonts-noto-cjk fonts-dejavu-core
/usr/bin/python3 scripts/render_bpe_trace.py
```

脚本从 `tokenizer.compact` 读取每轮选中的合并记录，逐条核对输入和结果 ID 后生成[原理动图](../docs/images/bandana-bpe.gif)。
