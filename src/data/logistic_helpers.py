"""
多任务 ICL 的序列约定（token / role / segment 常量）与序列模板构造。

一条输入序列的布局（总长度 L）：

    [PRIOR_TOKEN, (x,y)×T] × K 个先验任务     ← 先验前缀，仅作条件信息
    TARGET_TOKEN                              ← 先验与目标任务的分隔符
    (x,y) × num_evidence_tokens               ← 目标任务已观测点
    THINKING_TOKEN × num_thinking_tokens      ← 可选"思考"槽位（不监督）
    (x,y) × num_pred                          ← 目标任务待预测点（唯一被监督）

role_ids 决定哪些位置参与 loss，是本项目的核心约定之一。
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple

# 特殊 token 用远小于正常输入范围的负数做哨兵值：数据按训练集均值/方差标准化后
# 大致落在 [-5, 5]，因此这些值不会与真实数据点混淆。
PRIOR_TOKEN_X = -10.0
TARGET_TOKEN_X = -11.0
SEP_TOKEN_X = -12.0
THINKING_TOKEN_X = -13.0
# 每个位置的"角色"，用于构造 loss 掩码（见 models/multi_task_implicit_model.py）：
#   ROLE_PRIOR      —— 先验任务的数据点，仅作条件
#   ROLE_EVIDENCE   —— 目标任务已观测点（含 TARGET_TOKEN 本身），仅作条件
#   ROLE_THINKING   —— 预留的思考槽位，不监督（对应 num_thinking_tokens）
#   ROLE_PREDICTION —— 目标任务待预测点，唯一参与 loss 的角色
#   ROLE_PADDING    —— 补齐位
# Only calculate loss for the prediction tokens
ROLE_PRIOR = 0      
ROLE_EVIDENCE = 1  
ROLE_THINKING = 2   
ROLE_PREDICTION = 3
ROLE_PADDING = -1

# y label space: {0, 1}, -1 is padding
Y_PADDING = -1

# 填充值：模型输入用的是"右移一位后的 y"（见 _prepare_input_sequence），
# 序列首个位置没有前一个观测值，用 Y_PADDING 占位；分类任务中 y∈{0,1}，故 -1 无歧义。
SEG_PRIOR  = 0
SEG_TARGET = 1

def make_transform(
    transform_name: str,
    x_dim: int,
    generator: Optional[torch.Generator] = None,
) -> Optional[nn.Module]:
    """
    Create a fresh transform module.

    NOTE:
      - This is intentionally a factory so we can resample flow params per batch/sample.
      - Returned module is CPU by default.

    变换作用在回归权重 w 上（而非 x）：w' = f(w)。用于构造训练先验之外的
    复杂/非高斯先验，是论文中"分布偏移"评测的关键开关；
    transform_name="identity" 时返回 None，表示不做变换。
    """
    from data.transforms import RadialFlow, PlanarFlow, ChaoticFlow, ComposedFlow, SpiralFlow

    name = str(transform_name).lower()
    if name == "identity":
        return None
    if name == "radial_flow":
        return RadialFlow(x_dim, generator=generator)
    if name == "planar_flow":
        return PlanarFlow(x_dim, generator=generator)
    if name == "chaotic_flow":
        return ChaoticFlow(x_dim, generator=generator)
    if name == "spiral_flow":
        return SpiralFlow(x_dim, generator=generator, verbose=False)
    if name == "composed_flow":
        return ComposedFlow(x_dim, depth=12, generator=generator)
    raise ValueError(f"Unsupported transform: {transform_name}")


def as_token_vec(token, x_dim: int, dtype=torch.float32) -> torch.Tensor:
    """
    Ensure token becomes a 1D tensor of shape [x_dim].
    Supports scalar or vector tokens.

    把标量哨兵值（如 PRIOR_TOKEN_X）扩展成 [x_dim] 向量，以便与真实 x 行
    拼接在同一个输入通道里。
    """
    t = torch.as_tensor(token, dtype=dtype)
    if t.ndim == 0:
        return t.repeat(x_dim)
    if t.numel() == 1:
        return t.view(1).repeat(x_dim)
    assert t.shape[-1] == x_dim, f"Token dim mismatch: token has {t.shape}, expected last dim {x_dim}"
    return t.view(x_dim)


def build_templates(
    K: int,
    T: int,
    T_ctx: int,
    x_dim: int,
    num_evidence_tokens: int,
    num_thinking_tokens: int,
    add_task_ids: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build per-sequence templates that are identical for all samples.
    These include:
      - token rows (PRIOR/TARGET/THINKING)
      - seg/task/role ids
      - Y initialized to padding (X for data rows filled later)

    模板对所有样本都相同，因此这里只构造一次；之后 collator 每个 batch 只需把
    真实数据"填"进对应行，避免逐样本重建整条序列。
    注意：参数 add_task_ids 当前在本函数内并未使用（仅保留签名），task id 的实际
    写入由各 collator 自行完成。
    """
    # 总长度：K 个先验任务各占 (1 个 token + T 个数据点)，加上 TARGET token，
    # 再加上目标任务的 T_ctx 个数据点与可选的 thinking 槽位。
    L = K * (T + 1) + 1 + T_ctx + num_thinking_tokens

    X_tpl = torch.zeros(L, x_dim, dtype=torch.float32)
    Y_tpl = torch.full((L, 1), Y_PADDING, dtype=torch.float32)

    seg_tpl  = torch.zeros(L, dtype=torch.long)
    task_tpl = torch.zeros(L, dtype=torch.long)
    role_tpl = torch.zeros(L, dtype=torch.long)

    prior_token = as_token_vec(PRIOR_TOKEN_X, x_dim)
    target_token = as_token_vec(TARGET_TOKEN_X, x_dim)
    thinking_token = as_token_vec(THINKING_TOKEN_X, x_dim)

    pos = 0

    # Prior blocks: [PRIOR_TOKEN] + T data rows
    for t in range(K):
        X_tpl[pos] = prior_token
        task_tpl[pos] = t
        role_tpl[pos] = ROLE_PRIOR
        pos += 1

        task_tpl[pos:pos+T] = t
        role_tpl[pos:pos+T] = ROLE_PRIOR
        pos += T

    # TARGET_TOKEN：分隔先验前缀与目标任务；它本身记为 EVIDENCE（不监督）
    X_tpl[pos] = target_token
    seg_tpl[pos] = SEG_TARGET
    task_tpl[pos] = K
    role_tpl[pos] = ROLE_EVIDENCE
    pos += 1

    # 目标任务的"已观测"点：作为条件输入，不参与 loss
    if num_evidence_tokens > 0:
        seg_tpl[pos:pos+num_evidence_tokens] = SEG_TARGET
        task_tpl[pos:pos+num_evidence_tokens] = K
        role_tpl[pos:pos+num_evidence_tokens] = ROLE_EVIDENCE
        pos += num_evidence_tokens

    # Thinking rows
    if num_thinking_tokens > 0:
        X_tpl[pos:pos+num_thinking_tokens] = thinking_token
        seg_tpl[pos:pos+num_thinking_tokens] = SEG_TARGET
        task_tpl[pos:pos+num_thinking_tokens] = K
        role_tpl[pos:pos+num_thinking_tokens] = ROLE_THINKING
        pos += num_thinking_tokens

    # 目标任务的"待预测"点：唯一被监督的位置（role=ROLE_PREDICTION）
    num_pred = T_ctx - num_evidence_tokens
    if num_pred > 0:
        seg_tpl[pos:pos+num_pred] = SEG_TARGET
        task_tpl[pos:pos+num_pred] = K
        role_tpl[pos:pos+num_pred] = ROLE_PREDICTION

    return X_tpl.contiguous(), Y_tpl.contiguous(), seg_tpl.contiguous(), task_tpl.contiguous(), role_tpl.contiguous()
