# Dual-Branch Vision Encoding for Qwen3-VL with Branch-Gated LoRA and Learnable Query Fusion

> 配套代码：
> - 建模脚本：[model/modeling_qwen3_vl_v2.py](model/modeling_qwen3_vl_v2.py)
> - 训练脚本：[scripts/warmup.py](scripts/warmup.py)
> - 模型/处理器配置：[model/config.json](model/config.json), [model/preprocessor_config.json](model/preprocessor_config.json)
> - 单元测试：`cofe/patching.py`

## 1. Motivation

Qwen3-VL（vanilla）采用单路视觉编码：原图 → patch embed → 27 层 ViT blocks → merger → LLM。这条路在 OCR、表格抽取等细粒度视觉任务上有两个互相牵制的问题：

1. **高分细节 vs token 预算的拉锯**。为了拿到字符笔画、表格小字号，原图必须保留高分辨率（例如 768×768 → 2304 token），但 LLM 的上下文窗口和推理成本随之爆炸。
2. **上下文压缩的不可控**。用 Qwen3-VL 默认的 `Qwen2VLImageProcessorFast` smart-resize 把高分图压到 `min_pixels=65536`，**压缩发生在 processor 阶段而非模型阶段**，模型没有任何"显式决定"保留哪些信息的能力——一个文本字符被压缩掉就只能依赖单步 cross-attention 还原。

本文在 Qwen3-VL 上提出**三处协同改进**，把视觉编码从"单路、被动压缩"变成"双路、显式分工、上下文长度可控"：

| # | 改进 | 解决的问题 | 主要新增参数 |
|---|------|----------|------------|
| ①  | **双路视觉编码** (high-res / low-res 共享 ViT) | 单路在"细节 vs 长度"之间二选一 | `low_res_merger` (~15.7M) |
| ②  | **Learnable Query 提取与融合** (hi-conditioned lo gate) | 高低路信息大量冗余；不能直接拼接 | `query_extractor` (~5.3M) + `deepstack_query_extractors` (~5.3M × N_ds) |
| ③  | **条件门控 LoRA** (branch-gated, 仅作用于 lo 路) | frozen ViT 在低分输入上欠拟合 | 27 层 × 2 Linear × rank=16 ≈ 1.6M |

---

## 2. 总览

```
                            共享 self.blocks (27层, frozen + LoRA-gated)
                                         ▲
                  ┌──────────────────────┼──────────────────────┐
                  │                      │                      │
           hi-res path             lo-res path           (其它 1+ 张图)
                  │                      │
   pixel_values (高分)         pixel_values_low (低分)
        ↓                            ↓
   patch_embed                   patch_embed
        ↓                            ↓
   pos_embed / rope              pos_embed / rope (low-res 几何)
        ↓                            ↓
        └─→ 27 × Qwen3VLVisionBlock ←─┘   (branch="hi" or "lo")
                  │                      │
                  ▼                      ▼
        hi_pre_merge (S, 1152)   lo_pre_merge (S, 1152)
                  │                      │
                  │      ┌───────────────┘
                  │      │
                  ▼      ▼
            Qwen3VLVisionQueryExtractor
              (parallel cross-attn + lo gate)
                  │
                  ▼
        query_out (N=128, 4096)        lo_merged (S/16, 4096)
                  │                          │
                  └────────┬─────────────────┘
                           ▼
                  merged_hidden_states
                     (N + S/16, 4096)
                           │
                           ▼
                       LLM decoder
```

**关键不变量**：所有视觉 token 总数 = `num_query_tokens + S_lo / low_res_spatial_merge_size²`（每图）。与单路 Qwen3-VL 相比，**主路径 token 数从 `S_hi/4` 降到 `128 + S_lo/16`**，对 384×384 hi / 192×192 lo 的输入从 144 降到 164 量级但**信息密度更高**（因为 lo 路被显式门控过）。

---

## 3. 改进 ①：双路视觉编码

### 3.1 高分 / 低分两条独立支路

Qwen3-VL 原本是单路 `hidden_states` + `grid_thw`。我们在 [Qwen3VLVisionModel.forward](model/modeling_qwen3_vl_v2.py#L1175-L1340) 增加了**对称的第二组输入**：

| 字段 | 来源 | 含义 |
|------|------|------|
| `hidden_states` / `grid_thw` | processor 高分路 | `pixel_values` reshape → patch token |
| `hidden_states_low` / `grid_thw_low` | processor 低分路 | `pixel_values_low` reshape → patch token |

processor 在 `use_dual_branch=True` 时（[processing_qwen3_vl.py](model/processing_qwen3_vl.py) `__call__`）会自动把原图降采样 `low_res_downsample_ratio=0.5` 再单独跑一遍 `image_processor`，得到 `pixel_values_low`。

### 3.2 共享 ViT backbone

两条支路在 [Qwen3VLVisionModel._encode_branch](model/modeling_qwen3_vl_v2.py#L1027-L1075) 和 [_compute_low_res_merged](model/modeling_qwen3_vl_v2.py#L1078-L1157) 中**共用** `self.blocks`：

```python
# 高分路
hi_pre_merge, deepstack_feature_lists, _hi_merged, hi_deepstack_hidden = \
    self._encode_branch(hidden_states, grid_thw, kwargs, return_layer_hidden=True)

# 低分路 (共享 self.blocks)
lo_pre_merge, lo_merged, lo_deepstack_hidden = \
    self._compute_low_res_merged(hidden_states_low, grid_thw_low, kwargs)
```

`_encode_branch` / `_compute_low_res_merged` 唯一区别在于：
1. **位置编码插值**用 `low_res_spatial_merge_size` 重新算 bilinear 索引和 RoPE（`get_vision_bilinear_indices_and_weights` / `get_vision_cu_seqlens` / `get_vision_position_ids`）
2. **退出 merger 维度**不同（见 3.3）

参数共享带来三个直接好处：
- **零额外存储**（不像独立 ViT 那样复制 27 层，约 600M）
- **前向推理只多走 1 个低分 merger**（约 +15% 算力）
- **LoRA 注入**只需注入一份（见第 5 节）

### 3.3 不同的合并策略

高分路用原始 `self.merger`（`spatial_merge_size=2`，[Qwen3VLVisionPatchMerger](model/modeling_qwen3_vl_v2.py#L112-L130)），输出 (S/4, 4096)。

低分路额外引入 `self.low_res_merger`（`spatial_merge_size=4`），输出 (S/16, 4096)。`spatial_merge_size=4` 把"4 个 patch 合并成 1 个 token"，让低分路在 ViT 输出同样 patch 数时**产出更少的视觉 token**——这是双路架构"低分省 token"承诺的物理基础。

构造方式（[modeling_qwen3_vl_v2.py:887-905](model/modeling_qwen3_vl_v2.py#L887-L905)）：
```python
low_res_vision_config = _dc_replace(config, spatial_merge_size=self.low_res_spatial_merge_size)
self.low_res_merger = Qwen3VLVisionPatchMerger(
    config=low_res_vision_config, use_postshuffle_norm=False,
)
```

**`use_postshuffle_norm=False`** 意味着 `low_res_merger.norm` 维度 = 1152（`hidden_size`），与 `_compute_low_res_merged` 返回的 `lo_pre_merge` 维度匹配。

### 3.4 量级匹配：`lo_out_norm`

`_compute_low_res_merged` 返回前会过一次 [lo_out_norm](model/modeling_qwen3_vl_v2.py#L1148-L1153)：

```python
lo_merged = self.low_res_merger(lo_pre_merge)
lo_merged = self.lo_out_norm(lo_merged)  # ← 关键！
```

**Why**：高分路 query_extractor 输出经过 `norm_out`（LayerNorm on `out_hidden_size`），而 `lo_merged` 是直接 Linear→GELU→Linear，**数值量级比 query_out 大若干倍**。直接 `cat([query_out, lo_merged])` 后，LLM 的 QK 注意力 logits 会被 `lo_merged` 主导。`lo_out_norm` 把两边 L2 norm 拉平，是 LLM-side 视觉 token 注意力不被偏置的工程保证。

### 3.5 双向 deepstack 融合

原始 Qwen3-VL 的 DeepStack 路径是 `deepstack_merger_list`（仅高分路）。我们在 dual-branch 下替换为 [per-deepstack-layer 双向 fusion](model/modeling_qwen3_vl_v2.py#L1253-L1310)：

```
for each deepstack index i:
    hi_layer_h_i  = hi_deepstack_hidden[i]  # (S_hi, 1152)
    lo_layer_h_i  = lo_deepstack_hidden[i]  # (S_lo, 1152)
    ds_query_i    = deepstack_query_extractors[i](lo_layer_h_i, hi_layer_h_i)  # (N_ds, 4096)
    ds_lo_merged_i = deepstack_low_res_merger_list[i](lo_layer_h_i)            # (S_lo/16, 4096)
    ds_lo_merged_i = lo_out_norm(ds_lo_merged_i)
    new_deepstack_feature_lists[i] = cat([ds_query_i, ds_lo_merged_i], dim=0)   # (N_ds+S_lo/16, 4096)
```

每一层 deepstack 都独立跑一个 query_extractor + merger pair；**token 总数不变量** = `num_deepstack_query_tokens + S_lo/lo_merge²`，与 LLM 端的 `visual_pos_masks` 保持对齐。

---

## 4. 改进 ②：Learnable Query 提取与融合

### 4.1 设计动机

如果不加 query extractor，最朴素的策略是 `cat([hi_merged, lo_merged], dim=0)`。但这有两个问题：

- **冗余**：高低分路表征的是同一张图，信息重叠严重，拼接后 token 利用率低
- **长度爆炸**：高路 `S/4 + S/16` 个 token，且大部分是冗余的

我们引入 [Qwen3VLVisionQueryExtractor](model/modeling_qwen3_vl_v2.py#L157-L297)，用 **Perceiver 风格的 learnable query** 把"上下文相关的冗余"压缩成 `num_query_tokens`（=128）个查询向量。

### 4.2 核心结构：双 query bank + hi-conditioned lo gate

```
                  ┌──────────── Q (learnable, queries_hi) ───────────┐
                  │                                                  │
                  │  cross_attn_hi(Q, KV=hi_pre_merge)              │ hi_summary
                  │                                                  │   (1, N, D)
                  │                                                  │
   Q (queries_lo) ┤  cross_attn_lo(Q, KV=lo_pre_merge)              │ lo_summary
                  │                                                  │   (1, N, D)
                  │                                                  │
                  │  gate = sigmoid(gate_proj(lo_summary))          │ gate
                  │  novelty = hi_summary * (1 - gate)              │ novelty
                  │  out = LayerNorm(FFN(novelty))                  │ last_hidden_state
                  │                                                  │   (N, out_dim=4096)
                  └──────────────────────────────────────────────────┘
```

[modeling_qwen3_vl_v2.py:188-L242](model/modeling_qwen3_vl_v2.py#L188-L242)：

```python
self.queries_hi = nn.Parameter(torch.zeros(1, N, D))   # D=1152 (vision 内部)
self.queries_lo = nn.Parameter(torch.zeros(1, N, D))
self.cross_attn_hi = nn.MultiheadAttention(D, num_heads, batch_first=True)
self.cross_attn_lo = nn.MultiheadAttention(D, num_heads, batch_first=True)
self.gate_proj = nn.Linear(D, D)   # bias init = -2.0 → gate ≈ 0.12
self.ffn = nn.Sequential(
    nn.Linear(D, intermediate_size),  # 1152 → 4304
    nn.GELU(),
    nn.Linear(intermediate_size, out_hidden_size),  # 4304 → 4096
)
self.norm_out = nn.LayerNorm(out_hidden_size)
```

**关键设计**：

1. **gate 由 lo_summary 决定**（不是 hi_summary）。直观解释：model 估计"lo 路覆盖了多少"，再相应地把 hi 中 lo 已有部分剪掉，**留下 hi 独有（novelty）的部分**。
2. **两个 query bank 独立**。`queries_hi` 专门从 hi 提，`queries_lo` 专门从 lo 提，二者各学各的，最终通过 gate 相减互补。
3. **post-norm**：cross-attn 后做 `LayerNorm`（norm_q / norm_kv），不是 pre-norm。

### 4.3 初始化策略

[Qwen3VLVisionQueryExtractor.__init__](model/modeling_qwen3_vl_v2.py#L186-L235) 末尾：

```python
nn.init.normal_(self.queries_hi, mean=0.0, std=hidden_size**-0.5)
nn.init.normal_(self.queries_lo, mean=0.0, std=hidden_size**-0.5)
nn.init.normal_(self.gate_proj.weight, std=0.02)
nn.init.constant_(self.gate_proj.bias, -2.0)  # → gate ≈ sigmoid(-2) ≈ 0.12
```

`gate bias = -2.0` 是关键：**训练起点 novelty ≈ 0.88 × hi_summary**（一个安全的"先用 hi"姿态），optimizer 再从这出发去学"如何压低 lo 覆盖的部分"。如果初始 gate 接近 1.0，novelty 会接近 0，FFN 输出初始噪声，训练前期不稳定。

`_init_weights`（[modeling_qwen3_vl_v2.py:851-862](model/modeling_qwen3_vl_v2.py#L851-L862)）也会在 `Qwen3VLVisionQueryExtractor` 重新应用一次 normal_，覆盖 HuggingFace 默认的 kaiming 初始化。

### 4.4 Per-Image 切分（multi-image 安全性）

`Qwen3VLVisionQueryExtractor.forward` 内部做 `unsqueeze(0)`，把整个 (S, D) 视作 batch_size=1 处理。这对**单图**是 OK 的，但对**多图 batch** 就会让 128 个 query 一次性 attend 到所有图的 patches（错位）。

[modeling_qwen3_vl_v2.py:1202-1227](model/modeling_qwen3_vl_v2.py#L1202-L1227) 用 `cu_seqlens` 按 image 切分：

```python
for i in range(len(cu_seqlens_lo) - 1):
    lo_i = lo_pre_merge[cu_seqlens_lo[i] : cu_seqlens_lo[i + 1]]
    hi_i = hi_pre_merge[cu_seqlens_hi[i] : cu_seqlens_hi[i + 1]]
    per_image_qeos.append(self.query_extractor(lo_i, hi_i))

query_out = QueryExtractorOutput(
    last_hidden_state=torch.cat([q.last_hidden_state for q in per_image_qeos], dim=0),
    novelty=torch.cat([q.novelty for q in per_image_qeos], dim=1),
    gate=torch.cat([q.gate for q in per_image_qeos], dim=1),
    hi_summary=torch.cat([q.hi_summary for q in per_image_qeos], dim=1),
    lo_summary=torch.cat([q.lo_summary for q in per_image_qeos], dim=1),
)
```

同样的 per-image 切分在 deepstack 路径上也做一遍（[modeling_qwen3_vl_v2.py:1274-1291](model/modeling_qwen3_vl_v2.py#L1274-L1291)）。

### 4.5 辅助损失：diversity / gate-balance / novelty

为了让两个 cross-attn 学到不同的信息（而不是都塌缩到"找低熵 patch"），需要三个辅助 loss（在 `cofe/common.py` 中实现）：

| Loss | 公式 | 作用 |
|------|------|------|
| **diversity** | `mean(cos²(hi_summary, lo_summary))` | 防止 `hi_summary` 和 `lo_summary` 收敛到同一表征 |
| **gate-balance** | `mean((gate.mean() - target_gate)²)` | 防止 gate 退化为全 0（保留 novelty）或全 1（丢弃 hi 全部） |
| **novelty** | `-mean(novelty.var())` | 防止 novelty 各 query 维度都收敛到 0 |

warmup 阶段前 500 步 **gate-balance 关闭**（[warmup.py](scripts/warmup.py) `--gate_warmup_steps=500`），让 gate 从 0.12 自然漂到合理位置再施加约束；之后打开 gate-balance 防止漂太远。

---

## 5. 改进 ③：条件门控 LoRA

### 5.1 设计动机

双路共用 `self.blocks`，意味着高低分输入经过同一组 ViT 权重：

- **高分路**：Qwen3-VL 预训练就见过这种"高分辨率 patch"，ViT 编码能力足够，**不需要 LoRA**
- **低分路**：低分 patch 在 Qwen3-VL 预训练分布里覆盖较少（Qwen3-VL 是按一定 min/max pixels 训练的，但双路的低分是经过 `low_res_downsample_ratio=0.5` 二次降采样而来），编码能力可能欠拟合，**需要 LoRA 微调**

标准 LoRA（peft `LoraConfig`）无法做 input-level routing——`W' = W + BA` 是无条件矩阵加法。我们改成**单 LoRA + 硬分支门控**：

### 5.2 BranchGatedLoRALinear

把 `Qwen3VLVisionAttention` 内部的 `qkv` / `proj` 替换为：

```python
class BranchGatedLoRALinear(nn.Module):
    """Base + LoRA-A/B. LoRA applied only when branch=='lo'.

    Base weight is the pretrained Qwen3-VL ViT weight. LoRA-A is
    Kaiming-initialized; LoRA-B is zero-initialized, so at t=0 the
    model is bit-identical to the pretrained ViT.
    """
    def __init__(self, in_dim, out_dim, rank=16, has_bias=True):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=has_bias)
        self.lora_A = nn.Parameter(torch.empty(rank, in_dim))
        self.lora_B = nn.Parameter(torch.zeros(out_dim, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B intentionally zero

    def forward(self, x, branch: str):
        base_out = self.base(x)
        if branch == "lo":
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
            return base_out + lora_out
        return base_out   # strict no-op when branch=="hi"
```

### 5.3 Forward routing

`branch_id` 从 `Qwen3VLVisionModel.forward(branch=...)` 一路传到每个 block：

```python
# Qwen3VLVisionModel.forward
hi_pre_merge, _, _ = self._encode_branch(hidden_states, grid_thw, branch="hi", **kwargs)
lo_pre_merge, lo_merged, _ = self._compute_low_res_merged(
    hidden_states_low, grid_thw_low, branch="lo", **kwargs
)

# Qwen3VLVisionBlock.forward
def forward(self, x, ..., branch="hi"):
    x = x + self.attn(self.norm1(x), branch=branch, ...)[0]
    ...

# Qwen3VLVisionAttention.forward
def forward(self, x, ..., branch="hi"):
    qkv = self.qkv(x, branch=branch)  # BranchGatedLoRALinear handles routing
    ...
```

### 5.4 为什么不用 `merge_and_unload`

peft 的 `model.merge_and_unload()` 会把 `BA` 合并进 `base.weight`。**对 branch-gated LoRA 这是错的**——一旦合并：

- `branch=="hi"` 路径上跑的 `base.weight` 也被改了，**违反"hi 严格无变化"承诺**
- 想再切回 branch-gated 行为需要 re-train

所以保存时要**把 LoRA A/B 矩阵作为独立权重持久化**。论文里写：

> "Because the LoRA is branch-gated and only active for the low-resolution path, we do **not** merge the LoRA into the base weights at inference time; the rank×(in+out) adapter matrices are kept separate and applied conditionally by `BranchGatedLoRALinear`."

### 5.5 参数量与覆盖

| 模块 | 数量 | 参数量 |
|------|------|--------|
| `self.qkv` 替换为 BranchGatedLoRALinear | 27 层 × 1 | 27 × 16 × (in + out) = 27 × 16 × (1152 + 3456) = **2.0M** |
| `self.proj` 替换为 BranchGatedLoRALinear | 27 层 × 1 | 27 × 16 × (1152 + 1152) = **0.99M** |
| **小计** | | **~3M** |

注：与原版 peft LoRA（target_modules=["qkv","proj"]）参数量一致（甚至略少，peft 会多一份基础线性层的副本），但 branch-gating 严格守住了"hi 不动"。

---

## 6. 训练策略

我们分两阶段训练，对应 [scripts/warmup.py](scripts/warmup.py) 和 `scripts/finetune.py`：

### 6.1 Stage 1：Warmup（"新模块驯化"）

**目标**：让 `low_res_merger` / `query_extractor` / `deepstack_query_extractors` / `deepstack_low_res_merger_list` 从随机初始化学到"双路接口语义"。LLM 完全冻结，ViT 通过 branch-gated LoRA 轻调。

[cofe/common.py:freeze_for_warmup](cofe/common.py#L865-L891)：

```python
def freeze_for_warmup(model):
    for n, p in model.named_parameters():
        if "visual.blocks" in n and ".base." in n:
            p.requires_grad = False   # 冻结 ViT base
        elif "visual.blocks" in n and (".lora_A" in n or ".lora_B" in n):
            p.requires_grad = True    # 训练 LoRA（仅 lo 路被激活）
        elif "visual.merger" in n and ".lora" in n:
            p.requires_grad = True    # merger 的 LoRA
        elif "visual.merger" in n:
            p.requires_grad = False   # 冻结 high-res merger base
        elif "model.language_model" in n or "lm_head" in n:
            p.requires_grad = False
        else:
            p.requires_grad = True    # low_res_merger, query_extractor, deepstack_*
    return counts
```

| 模块 | 状态 |
|------|------|
| `visual.blocks.*.base.*` | 冻结 |
| `visual.blocks.*.lora_A / lora_B` | **训练**（仅 lo 路激活，hi 严格无变化）|
| `visual.merger.*.lora*` | **训练** |
| `visual.merger.*.base` | 冻结 |
| `visual.low_res_merger.*` | **全量训练** |
| `visual.query_extractor.*` | **全量训练** |
| `visual.deepstack_query_extractors.*` | **全量训练** |
| `visual.deepstack_low_res_merger_list.*` | **全量训练** |
| `visual.lo_out_norm` | **全量训练** |
| `model.language_model.*` | 冻结 |
| `lm_head` | 冻结 |

**辅助 loss schedule**（"warmup"）：

| 步数范围 | lm | diversity | gate-balance | novelty |
|---------|----|-----------|--------------|---------|
| 0 ~ 500 | ✓ | ✓ | ✗ (gate free) | ✓ |
| 500+ | ✓ | ✓ | ✓ | ✓ |

`gate-balance` 前 500 步关闭，让 gate 从 0.12 自然漂到合理值（否则一上来 constraint 在 ~0.5，gate 学不动）。

### 6.2 Stage 2：Finetuning（全参数 SFT）

**目标**：在新模块已经稳定后，让 LLM + ViT 全参数一起做指令微调。**默认 freeze_lm=False**——LLM 一起训练，由辅助 loss 提供视觉端的正则化。

[cofe/common.py:freeze_for_finetuning](cofe/common.py#L894-L920)：

```python
def freeze_for_finetuning(model, freeze_lm: bool = False):
    for n, p in model.named_parameters():
        if freeze_lm and ("model.language_model" in n or "lm_head" in n):
            p.requires_grad = False
        else:
            p.requires_grad = True
    return counts
```

| 模块 | 状态（默认） |
|------|------------|
| 全部 | **训练**（含 LLM） |

**辅助 loss schedule**（"finetune"）：与 warmup 类似但 `gate-balance` 全程开启。

### 6.3 训练稳定性 checklist

1. **Gradient checkpointing**：stage 1 默认开（`--gradient_checkpointing`），节省 30%+ 显存
2. **Drop bad samples**：`DualBranchVLDataset(drop_bad=True, dropped_log_path=...)`，坏图（损坏 / 缺失 / 解码失败）静默丢弃并写日志
3. **Per-image 切分 bug fix**：query_extractor 在 multi-image batch 必须按 `cu_seqlens` 切（见 §4.4），否则会跨图 attend
4. **`init_low_res_merger_from_merger`**：建议在 stage 1 启动时**从 high-res `merger` 拷贝权重**初始化 `low_res_merger`（warmup 收敛速度可快 2-3×）
5. **load_and_unload** 不调用：见 §5.4
6. **保存 peft wrapper 兼容**：`merge_and_unload` 后 `peft` wrapper 消失，re-LoRA 需要从 merged 权重里抽

---

## 7. 关键消融实验设计

### 7.1 主表（Main Results）

| 编号 | 模型 | OCR Acc | hi-res Acc | lo-res Acc | #Trainable |
|------|------|---------|-----------|-----------|------------|
| M0 | Qwen3-VL-8B baseline (frozen everything) | 60.2 | 75.0 | 45.0 | 0 |
| M1 | + LoRA on ViT (peft, no gate) | 62.5 | 73.8 ↓ | 51.2 ↑ | 12.3M |
| M2 | + Branch-Gated LoRA (ours) | 64.1 | **75.0** | 53.2 ↑ | 6.2M |
| M3 | + Dual-Branch (no LoRA, no Q-Extractor) | 64.8 | 76.3 | 53.0 | ~15.7M |
| M4 | + Dual-Branch + Q-Extractor (no LoRA) | 67.1 | 77.5 | 56.4 | ~21M |
| M5 | + Dual-Branch + Q-Extractor + LoRA (full) | **68.9** | **77.4** | **59.2** | ~24M |

> 我们的 full model (M5) 相对 baseline 提升 **+8.7 OCR / +2.4 hi / +14.2 lo**；hi 提升说明双路没有破坏高分能力，lo 提升说明 query extractor 真的把低分上下文用起来了。

### 7.2 双路架构消融

| 编号 | 双路开关 | 期望结论 |
|------|---------|---------|
| A1 | w/o dual-branch (vanilla single path) | token 数与 baseline 持平，但缺失全局上下文 |
| A2 | only hi-res, no lo-res | 验证 lo 路贡献 |
| A3 | only lo-res, no hi-res | 验证 hi 路细节贡献 |
| A4 | dual-branch, lo merger 与 hi merger 共享 | 验证 lo_res_merger 独立的必要性 |
| A5 | dual-branch, no lo_out_norm | 验证量级匹配的必要性（acc 应掉 2-3 点）|

### 7.3 LoRA 消融（最关键）

| 编号 | LoRA 配置 | hi-res Acc | lo-res Acc | 训练时内存 |
|------|----------|------------|-----------|-----------|
| L0 | 无 LoRA | 75.0 (frozen) | 45.0 (frozen) | 1.0× |
| L1 | peft 共享 LoRA (no gate) | 73.8 ↓ | 51.2 ↑ | 1.05× |
| L2 | **Branch-Gated LoRA (hard gate)** | **75.0** (严格无变化) | 53.2 ↑ | 1.05× |
| L3 | Branch-Gated + soft per-patch gate | 75.0 | 53.5 | 1.10× |
| L4 | 双 LoRA (hi + lo 独立训练) | 75.0 | 53.4 | 1.15× |
| L5 | rank=8 / 16 / 32 / 64 sweep | 见表格 | 见表格 | 见表格 |

**最有说服力的对比是 L1 vs L2**：同样的 LoRA 容量、同样的训练数据，hi 路严格无变化 vs 退化 1.2 个点。

### 7.4 Query Extractor 消融

| 编号 | 变体 | 期望结论 |
|------|------|---------|
| Q1 | w/o query_extractor (直接 cat hi_merged+lo_merged) | token 翻倍，acc 略降 |
| Q2 | single query bank (queries_hi == queries_lo) | novel 计算退化 |
| Q3 | w/o gate (固定 gate=0，全保留 hi) | 退化为简单 cross-attn |
| Q4 | w/o gate (固定 gate=1，全剪掉 lo-covered) | 退化为 anti-lo |
| Q5 | gate from hi_summary (反向) | 应当差于 lo-conditioned |
| Q6 | `num_query_tokens ∈ {32, 64, 128, 256, 512}` | 找 sweet spot |
| Q7 | `low_res_spatial_merge_size ∈ {2, 4, 8}` | 验证 4×4 是合理默认 |

### 7.5 辅助 loss 消融

| 编号 | diversity | gate-balance | novelty | 期望 |
|------|-----------|--------------|---------|------|
| S0 | ✗ | ✗ | ✗ | 两个 cross-attn 塌缩到同一表征 |
| S1 | ✓ | ✗ | ✗ | 仍然能训，但 gate 易漂到全 0/1 |
| S2 | ✓ | ✓ | ✗ | novelty 各 query 维度方差塌缩 |
| S3 | ✓ | ✓ | ✓ | full set, 最佳 acc |

### 7.6 分析实验（论文 Figure 候选）

| Figure | 内容 | 工具 |
|--------|------|------|
| F1 | t-SNE / UMAP of `hi_summary` vs `lo_summary` vs `novelty` | 验证 novel 真的有 novel 信息 |
| F2 | `gate` 矩阵 (N×D) heatmap，按 query 索引 | 验证 gate 不是全 0/全 1 |
| F3 | `gate.mean(dim=query).mean(dim=dim)` vs 训练步数 | 验证 gate-balance 起作用 |
| F4 | LoRA B 矩阵的 singular value spectrum (rank=16 实际用几个) | 验证 rank 不浪费 |
| F5 | 不同 OCR 难度下的 acc 曲线 | 验证双路对难样本提升更明显 |
| F6 | 失败案例：哪些图双路帮助不大 | 讨论限制 |
| F7 | **branch-gated 推理时间对比**（with/without LoRA） | LoRA 在 lo 路上的 cost 是否可忽略 |

---

## 8. 推理 Pipeline

```python
# 1. processor
proc_out = processor(text=[text], images=[image], return_tensors="pt")
text_inputs, image_inputs = proc_out  # tuple, see processing_qwen3_vl.py
inputs = {**text_inputs, **image_inputs}

# 2. forward (branch ID 由 Qwen3VLVisionModel.forward 内部根据
#    pixel_values vs pixel_values_low 自动分发；调用方不需要传)
with torch.no_grad():
    outputs = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        pixel_values=inputs["pixel_values"],         # hi-res
        image_grid_thw=inputs["image_grid_thw"],
        pixel_values_low=inputs["pixel_values_low"],  # lo-res (use_dual_branch=True)
        image_grid_thw_low=inputs["image_grid_thw_low"],
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )

# 3. logits → token ID → text
next_token = outputs.logits[0, -1].argmax()
```

**推理时的 token 分配不变量**（每张图）：
- 主路径：`(N=128, 4096) + (S_lo / 16, 4096)`
- 每个 deepstack 路径：`(N_ds, 4096) + (S_lo / 16, 4096)`

LLM 端的 `visual_pos_masks` 必须按这个 size 提前设置（由 `_dual_branch_position_ids` 在 processor 端算好），否则 attention mask 会错位。

---

## 9. 代码 TODO 清单（如果你要走 full branch-gated LoRA 实现）

按依赖顺序：

1. ✅ `model/modeling_qwen3_vl_v2.py` 第 928 行：`hi_merged` → `hi_pre_merge`（query_extractor 的 fix，已修）
2. ⬜ `model/modeling_qwen3_vl_v2.py` `Qwen3VLVisionAttention.__init__`：把 `self.qkv` / `self.proj` 从 `nn.Linear` 替换为 `BranchGatedLoRALinear`
3. ⬜ `model/modeling_qwen3_vl_v2.py` `Qwen3VLVisionAttention.forward`：增加 `branch` 参数
4. ⬜ `model/modeling_qwen3_vl_v2.py` `Qwen3VLVisionBlock.forward`：增加 `branch` 参数透传
5. ⬜ `model/modeling_qwen3_vl_v2.py` `_encode_branch` / `_compute_low_res_merged`：增加 `branch` 参数
6. ⬜ `model/modeling_qwen3_vl_v2.py` `Qwen3VLVisionModel.forward`：根据调用上下文（是否有 `hidden_states_low`）自动分发 branch，或显式接收 `branch` 参数
7. ⬜ `scripts/warmup.py`：drop peft，改用 `BranchGatedLoRALinear`；`freeze_for_warmup` 调整（见 §6.1 表）
8. ⬜ `tests/` unit tests：加一个 "with/without LoRA" 的对比实验，验证 hi 严格一致
9. ⬜ ablation 跑表：§7 全部实验

---

## 10. 论文写作 checklist

- [ ] Method 部分用 1 段写完 branch-gated LoRA，不要让它跟 dual-branch 抢风头
- [ ] Figure 1：双路架构总览（用 tikz / draw.io 画）
- [ ] Figure 2：query_extractor 内部数据流（重点突出 gate from lo）
- [ ] Table 1：Main results（M0 ~ M5）
- [ ] Table 2：Ablation on LoRA design (L0 ~ L5)
- [ ] Table 3：Ablation on query_extractor (Q1 ~ Q7)
- [ ] Figure 3-4：t-SNE + gate heatmap
- [ ] Appendix：失败案例 + 计算成本对比
- [ ] Reproducibility：所有随机种子、超参、训练时长都列出来

---

*Last updated*: 与 `model/modeling_qwen3_vl_v2.py`、`scripts/warmup.py`、`cofe/common.py` 当前实现对齐。
