# Protenix 在平头哥上的 FP16 推理

在已经配置好 Protenix、平头哥 Triton 和 PyTorch 的推理环境中，给进程分配一张 PPU。以下命令由仓库根目录启动。验证环境使用支持 `torch.bmm(..., out_dtype=torch.float32)` 的 PyTorch 2.10。

```bash
examples/protenix_gems.sh pred -i input.json -o output_gems \
    -n protenix-v2 -d fp16 --enable_tf32 false --use_default_params true
```

`-d fp16` 默认关闭 TF32，显式指定的 `--enable_tf32` 优先。默认使用 Torch 三角乘法、三角注意力和 LayerNorm。模型原有的 FP32 计算区间保留。

在设置了 `PPU_SDK` 的平头哥环境中，默认入口直接加载当前仓库里的推理内核，节省导入完整算子库的时间。运行日志中的 `FlagGems PPU FP16 scoped imports` 表示走了这条路径。预测结束时检查 `FlagGems calls` 中各项优化的实际调用次数。

FP16 预测遇到非有限坐标、非有限置信度、批处理中部分文件出错或没有完成预测时，命令返回非零退出码。检查运行日志和输出目录下的 `ERR`。已有的旧错误文件可保留。

## 对照方式

在相同机器、相同精度下，复用同一份模型权重、输入和随机数。分别运行以下命令可以区分原生 FP16 的数值问题与 FlagGems 加速带来的变化。

```bash
PROTENIX_GEMS_MODE=reference examples/protenix_gems.sh pred -i input.json -o output_reference \
    -n protenix-v2 -d fp16 --enable_tf32 false --use_default_params true
PROTENIX_GEMS_MODE=native examples/protenix_gems.sh pred -i input.json -o output_native \
    -n protenix-v2 -d fp16 --enable_tf32 false --use_default_params true
```

| 模式 | 矩阵乘法和数值处理 | FlagGems |
|---|---|---|
| 默认 `auto` | PPU 原生矩阵乘法，启用下述数值修复 | 按需使用融合内核，加载权重时减少临时初始化 |
| `reference` | 相同数值修复，全部使用 Torch 实现 | 无 |
| `native` | 原始模型计算，部分输入会溢出 | 无 |
| `fused` | 保留原始模型的精度和分组求和方式 | 只融合注意力相关运算，优化权重加载 |
| `full` | 沿用全量注册方式 | 注册全部支持的算子 |

`full` 复测全量注册，保留模型原有的数值处理。直接调用 `flag_gems.enable()` 也会全量注册。固定 seed 后，原生并行求和的顺序仍可能改变结果。做严格对照时，应使用同一份按序回放的随机数，逐样本核对坐标、五项置信度和有限性。分别记录首次启动以及预热后的多次预测耗时。

## 需要保留原生 FP16 计算方式时

已知原生 FP16 能正常产生有限输出、需要沿用原有舍入方式时，可以选择 `fused`。此模式适用于平头哥 FP16 推理。它保留原来的三角矩阵乘法、单体投影、分组求均值和 MSA 更新，启用注意力融合。原生并行求和仍可能使重复预测有差异。遇到溢出时预测会失败，使用默认 `auto` 可启用数值修复。

```bash
PROTENIX_GEMS_MODE=fused examples/protenix_gems.sh pred -i input.json -o output_fused \
    -n protenix-v2 -d fp16 --enable_tf32 false --use_default_params true
```

用 `native` 对照 `fused`，可以单独测量融合在原始计算方式下的收益。用 `reference` 对照 `auto`，可以测量两边都修复溢出时的加速效果。上述模式都检查输出是否有效。

## 计算方式

- 三角乘法保留 FP16 输入，用 FP32 保存长点积的结果，直到下一步 LayerNorm。原来的 FP16 写回可能溢出，造成后续归一化生成 NaN。较大的结果由 Triton 提前转置，后续归一化直接读取连续数据。
- Pairformer 的单体特征更新在二维输入上使用 FP32，避免门控投影和残差相加时溢出。开销较大的成对特征仍按模型的混合精度运行。
- 多序列比对（MSA）模块先保留输入，再执行原来的分块更新。每次更新后检查输出范围。发现非有限值时，按序列检查出错的行，只取这些行的原始特征和共享的成对特征用 FP32 重算。其余行保留原来的舍入结果。若重算仍失败，程序会报错。这个检查需要暂存一份 MSA 输入，并同步读取范围检查结果。日志中的 `msa_fp32_chunks` 为触发重算的分块数，每个分块可能涉及多条序列。
- 原子到 token 的分组均值按索引建立各段边界，以 FP32 按顺序累加。索引已排序时直接求均值，乱序时先做稳定排序，组内顺序保持不变。单原子输入的中间维度若有非标准步长，先整理为连续布局，避免跨批次取错值。空组输出零。越界索引、其他规约或不支持的布局沿用原始实现。
- FP16 三角注意力将两次偏置加法合并为一次读写，每次加法都按原来的 FP16 精度舍入。Softmax 和前后两次矩阵乘法仍由原生实现执行。模型内部 FP32 注意力沿用已有的偏置与 Softmax 融合，以及局部窗口偏置优化。
- 模型构建时省略即将被覆盖的截断正态随机初始化。非严格加载有缺项时，逐个确认对应参数在省略初始化后由模型显式置零，并在加载后仍全为零。其他缺项恢复随机数状态并按原方式重建。严格加载的错误照常抛出。
- 实现按张量类型、布局和数据量选择路径，保留循环次数、扩散步数和采样数量。没有针对模型名或输入编号设置规则。

## Python 接口

使用默认的 Torch 三角乘法、三角注意力和 FP16 自动混合精度，模型权重保持 FP32。在导入 Protenix 前设置 `LAYERNORM_TYPE=torch_layernorm`，按上述配置创建 FP16 推理 runner。使用标准 runner 的单样本输入，在单进程、单模型内使用以下上下文，退出时恢复原有函数。

```python
from flag_gems.patches.protenix import use_protenix_fp16
from flag_gems.patches.protenix_fp16 import native_protenix_fp16

with use_protenix_fp16() as counts:
    prediction = runner.predict(data)
print(counts)
```

需要与 `fused` 相同的行为时，使用 `use_protenix_fp16(preserve_native_math=True)`。默认模式的同精度 Torch 对照可将上下文换为 `native_protenix_fp16()`。每次预测应提供独立、内容相同的输入。上下文会临时修改进程内 Protenix 模块的绑定，避免与其他模型、训练、全量注册或其他推理上下文同时使用。

## 回归测试

```bash
export LAYERNORM_TYPE=torch_layernorm
pytest -q tests/test_ppu_protenix_fp16.py tests/test_ppu_half_pair_bias.py \
    tests/test_ppu_triangle_layout.py tests/test_ppu_protenix_fp32.py \
    tests/test_mul_mixed_storage.py tests/test_mul_strided.py
pytest -q --noconftest tests/test_protenix_cli_exit.py
python benchmark/bench_ppu_half_pair_bias.py
python benchmark/bench_ppu_triangle_layout.py
python benchmark/bench_mul_mixed_storage.py
```
