# MapPiece 演示

以下命令从仓库根目录执行，默认程序位于 `build/`。首次使用请先完成[首页的构建和 Qwen3 模型准备](../README.md)。

## 查看每次合并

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

把 `bandana` 替换成任意一个 1–256 个 ASCII 字母组成的词。这些词在 Qwen3 中恰好是一个预切分片段，便于单独观察 BPE。脚本从固定的 Qwen3-0.6B 源 JSON 读取合并次序，逐轮列举相邻候选，然后和生产 CLI 核对最终 ID。C++ 实际运行时从紧凑文件读取规则，用优先队列维护候选。使用其他构建目录时传入 `--cli 路径/compact-tokenize`。

## 对照编码和解码

Qwen demo 用固定版本的 Hugging Face `tokenizers` 加载同一个模型的源 JSON。可以直接比较任意受支持的输入，也可以把一组 ID 单独交给两边解码。

```bash
.venv/bin/python demo/compare.py --model-dir models/qwen3-0.6b --text '你好，世界！'
.venv/bin/python demo/compare.py --model-dir models/qwen3-0.6b --decode '7053,3362'
```

输出中的 `Encode IDs equal` 和 `Decode text equal (HF-compatible)` 分别表示两侧编码与解码是否一致。出现差异时脚本返回非零退出码。Qwen 参考进程的内存包含 Python 解释器，耗时包含绑定开销。传入 `--output report.json` 可以保存完整数据。

Gemma demo 使用独立的 SentencePiece C++ 参考程序。在 Debian / Ubuntu 上安装 `libsentencepiece-dev` 后执行以下命令。

```bash
.venv/bin/python scripts/prepare_models.py --model gemma3-270m
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_REFERENCE_TOKENIZER=ON
cmake --build build -j2
.venv/bin/python demo/compare.py --model-dir models --text '你好，世界！'
```

## 重新生成首页动图

在已准备 Qwen3-0.6B、编译好 CLI 的 Debian / Ubuntu 环境中执行以下命令。绘图脚本使用 Pillow、Noto Sans CJK 和 DejaVu Sans Mono。这些是绘图依赖。

```bash
sudo apt-get install python3-pil fonts-noto-cjk fonts-dejavu-core
/usr/bin/python3 scripts/render_bpe_trace.py
```

脚本从上述终端 demo 读取同一组已校验的步骤，生成 [bandana-bpe.gif](../docs/images/bandana-bpe.gif)。每个片段在画面中的宽度对应原词中覆盖的字节数，可以沿着同一位置观察边界何时消失。
