# Protenix 在平头哥上的 FP32 推理

在装有 Protenix 和平头哥 Triton 的环境中，用同一张已分配的卡运行以下两条命令。脚本读取本仓库的 FlagGems 源码。每个进程运行一个模型，输入可以是单个 JSON 文件或一组输入所在的目录。

```bash
examples/protenix_gems.sh pred -i input.json -o output_gems \
    -n protenix-v2 -d fp32 --enable_tf32 false --use_default_params true
PROTENIX_GEMS_MODE=native examples/protenix_gems.sh pred -i input.json -o output_native \
    -n protenix-v2 -d fp32 --enable_tf32 false --use_default_params true
```

- Protenix 默认允许 TF32。严格 FP32 需要同时指定 `-d fp32 --enable_tf32 false`。两条命令都关闭矩阵乘法及 cuDNN 的 TF32，默认选择 Torch 三角注意力、三角乘法和 LayerNorm。显式传入的三角算子选项优先。
- 默认模式在平头哥的严格 FP32 推理中按需调用 FlagGems。结束时输出各算子的实际调用次数。设置 `PROTENIX_GEMS_MODE=native` 可运行原生对照，设置 `PROTENIX_GEMS_MODE=full` 可回到全量注册方式。复测全量注册请显式传入 `--triatt_kernel torch --trimul_kernel torch`，以保持配置一致。
- 平头哥的 [FP16 推理](protenix_ppu_fp16.md) 也有独立的按需接入方式。其他精度和其他设备的默认推理沿用全量注册。直接在程序中调用 `flag_gems.enable()` 也会全量注册。

## 在已有 Python 程序中使用

在导入 Protenix 前设置 `LAYERNORM_TYPE=torch_layernorm`。按上面的配置创建 FP32 runner，关闭 TF32，在单进程内用上下文包围推理循环。使用这个入口时，请移除同一进程中的全量注册。

```python
from flag_gems.patches.protenix import use_protenix_fp32

with use_protenix_fp32() as counts:
    for data in inputs:
        prediction = runner.predict(data)
        save_prediction(prediction)
print(counts)
```

上下文临时替换 Protenix 的三处 Python 函数，退出或抛出异常时恢复。仅用于单线程推理，避免与其他模型调用、训练或另一层上下文重叠。要求 Protenix 提供 `triangular.layers._attention`、`OpenFoldLayerNorm` 和 `modules.primitives._local_attention` 接口。

## 各项改动

- 矩阵乘法沿用 PPU 原生实现。三角注意力将两次加偏置和 Softmax 合在一起，保持两次加法的先后次序，复用临时分数张量。
- 对通道数不超过 64、至少 16,384 行的连续 FP32 输入，LayerNorm 每次处理多行，省去训练统计量的写回。多列向量减去均值后，再计算剩余偏差的平均值并扣除，减少常数行和近乎相等的数据在归一化时放大的舍入误差。求和时排除填充列。
- 在局部原子注意力中直接为各个窗口生成掩码并加上原有偏置。分数矩阵不超过 32 MiB 时，可将这些窗口一次交给原生注意力计算。该上限约束分数矩阵，实际显存还包含输入、输出及工作区。如需严格保留原分块方式，使用 `use_protenix_fp32(max_local_score_bytes=0)`。
- 命令行入口对加载 checkpoint 另做优化，略过即将被覆盖的截断正态随机初始化。检查加载结果，非严格加载出现缺项时，仅当这些参数在省略初始化后由模型显式置零且加载后仍为零，才可直接使用。其他缺项先恢复原初始化再重载。严格加载错误照常抛出。单独的 Python 算子上下文保留用户自己的模型加载方式。

模型预测和整条命令的计时范围不同。首次启动会导入 FlagGems 并编译当前输入所需的内核。批量任务可传入目录，复用同一个模型和已编译内核。对短任务，建议同时记录进程总耗时。

## 复查

```bash
LAYERNORM_TYPE=torch_layernorm pytest -q tests/test_ppu_protenix_fp32.py
LAYERNORM_TYPE=torch_layernorm python benchmark/bench_ppu_protenix_fp32.py
```

单算子脚本测量独立调用的同步耗时。模型对照还需要固定 checkpoint、输入特征、采样随机数及循环次数，在同一张物理卡交替运行，并按采样序号检查置信度和坐标。
