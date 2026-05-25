# FlashInfer Benchmark Documentation

## Overview

本目录包含4个FlashInfer attention API的benchmark脚本，用于测试不同shape下的性能表现。

## API 列表

| 脚本 | API | 说明 |
|------|-----|------|
| bench_batch_prefill_ragged.py | BatchPrefillWithRaggedKVCacheWrapper | 非分页Ragged KV Cache预填充 |
| bench_batch_prefill_paged.py | BatchPrefillWithPagedKVCacheWrapper | 分页KV Cache预填充 |
| bench_batch_mla.py | BatchMLAPagedAttentionWrapper | DeepSeek MLA配置 |
| bench_batch_decode.py | BatchDecodeWithPagedKVCacheWrapper | 分页KV Cache解码 |

## 公共模块

`bench_common.py` 提供共享工具函数：

- `dtype`: 默认数据类型 BF16
- `page_block_size`: 默认16
- `setup_workspace()`: 创建workspace buffer
- `setup_paged_kv_indptr()`: 设置分页KV cache的indptr
- `run_with_profiler()`: 使用torch.profiler计时
- `compute_reps()`: 动态计算reps次数
- `get_csv_path()`: 生成带时间戳的CSV路径

## 测试配置

### BatchPrefillWithRaggedKVCacheWrapper

- **headdim**: `[64,64]`, `[128,128]`, `[192,128]`, `[256,256]`
- **batch_size**: `[1, 4, 16, 64]`
- **seq_len**: `[1024, 4096, 8192, 16384]`
- **causal**: True
- **target_kernels**: `["BatchPrefillWithRaggedKVCacheKernel", "PersistentVariableLengthMergeStates"]`

### BatchPrefillWithPagedKVCacheWrapper

- **headdim**: `[64, 128, 256]`
- **batch_size**: `[1, 4, 16, 64]`
- **seq_len**: `[1024, 4096, 8192, 16384]`
- **causal**: True
- **target_kernels**: `["BatchPrefillWithPagedKVCacheKernel"]`

### BatchMLAPagedAttentionWrapper

- **headdim**: `ckv=512, kpe=64` (DeepSeek MLA配置)
- **batch_size**: `[1, 4, 16, 64]`
- **seq_len**: `[1024, 4096, 8192, 16384]`
- **num_heads**: `[64, 128]`
- **causal**: False
- **target_kernels**: `["BatchMLAPagedAttentionKernel"]`

### BatchDecodeWithPagedKVCacheWrapper

- **headdim**: `[64, 128, 256]`
- **batch_size**: `[1, 4, 16, 64]`
- **seq_len**: 1 (decode模式)
- **target_kernels**: `["BatchPrefillWithPagedKVCacheKernel"]`

## FLOPs 计算

### Causal Attention (Prefill)

```
flops = batch_size * seq_len * (seq_len + 1) * num_qo_heads * num_kv_heads * (head_dim_qk + head_dim_vo)
```

### Non-Causal Attention (Full)

```
flops = 2 * batch_size * seq_len * seq_len * num_qo_heads * num_kv_heads * head_dim
```

### MLA

```
flops = 2 * batch_size * num_heads * (2 * head_dim_ckv + head_dim_kpe) * seq_len
```

### Decode

```
flops = 2 * batch_size * seq_len * num_qo_heads * num_kv_heads * head_dim
```

## 动态Reps调整

大shape的case执行时间长，通过`compute_reps()`动态调整reps次数：

| workload (batch_size * seq_len * head_dim) | reps |
|-------------------------------------------|------|
| < 1e5 | 100 |
| < 1e6 | 50 |
| < 1e7 | 25 |
| < 1e8 | ~12 |
| < 1e9 | ~6 |
| >= 1e9 | ~3 |

## 输出格式

CSV文件字段：
- `api`: API名称
- `batch_size`: 批次大小
- `seq_len`: 序列长度
- `num_qo_heads` / `num_heads`: Query heads数
- `num_kv_heads`: KV heads数
- `head_dim` / `head_dim_qk` / `head_dim_ckv`: 各head维度
- `time_ms`: 执行时间(毫秒)
- `bandwidth_GB_s`: 内存带宽
- `tflops`: 计算吞吐量(TFLOPs)

## 运行方式

```bash
cd /tmp  # 或任意工作目录
python /data/McFlashInfer/benchmarks/bench_batch_prefill_ragged.py
python /data/McFlashInfer/benchmarks/bench_batch_prefill_paged.py
python /data/McFlashInfer/benchmarks/bench_batch_mla.py
python /data/McFlashInfer/benchmarks/bench_batch_decode.py
```

CSV文件将生成在脚本执行时的当前工作目录下，文件名带时间戳（如`BatchPrefillWithRaggedKVCacheWrapper_20260525_074054.csv`）。

## 注意事项

1. **torch.profiler**: 使用`torch.profiler`进行CUDA kernel计时，统计指定kernel的device_time总和
2. **MLA API**: 当前环境MLA运行会报错`invalid argument`，可能需要特定硬件支持
3. **Decode模式**: Decode的seq_len固定为1，因为每次只处理一个token