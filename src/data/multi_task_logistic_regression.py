"""
合成多任务逻辑回归数据（论文分类实验的主线）。

一个"任务"= 由权重 w 决定的逻辑回归分类器；一个"序列"= K 个先验任务 + 1 个目标任务，
每个任务各含 sequence_length 个已观测点。模型看过先验任务的数据后，要预测目标任务的
待预测点——即 in-context 的层次贝叶斯推断设定。

本文件负责：先验族与参数采样（含重尾 student_t）、可选 flow 变换、w_bank 预计算，
以及把数据集包装成 PyTorch Lightning DataModule。
"""
from typing import Tuple, Optional, List, Union, Callable, Literal, Any, Dict

import math

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import random
from data.f_theta import init_f_theta, apply_f_theta
from data.logistic_helpers import *
from data.logistic_batch_collator import LogisticBatchCollator

class MultiTaskSyntheticLogisticDataset(Dataset):
    """合成数据集：__getitem__ 只返回索引，真正的 batch 张量由 collate_fn 生成。"""

    def __init__(
        self,
        num_samples: int,
        num_prior_tasks: int,
        sequence_length: int,
        sample_num_prior_tasks: bool = False,
        min_num_prior_tasks: int = 0,
        max_num_prior_tasks: Optional[int] = None,
        context_length: int = None,
        num_evidence_tokens: int = 0,
        num_thinking_tokens: int = 0,
        x_dim: int = 1,
        distribution_names: List[str] = ["normal"],
        distribution_probs: Optional[List[float]] = None,
        transform_name: str = "identity",
        student_t_df: Optional[float] = None,
        student_t_df_list: Optional[List[float]] = None,
        w_mean: float = 0.0,
        w_std: float = 1.0,
        w_mean_min: Optional[float] = None,
        w_mean_max: Optional[float] = None,
        w_std_min: Optional[float] = None,
        w_std_max: Optional[float] = None,
        x_mean: float = 0.0,
        x_std: float = 1.0,
        add_task_ids: bool = False,
        precompute: bool = True,              # now means "precompute w only"
        w_bank_dtype: torch.dtype = torch.bfloat16,  # prevent very heavy tail overflow
        transform_seed: Optional[int] = 122,
        transform_resample: str = "dataset",  # "dataset" (old behavior) | "batch" | "sample"
        transform_chunk_size: int = 8192,

        # ---- optional harder likelihood f_theta applied to s = x@w ----
        likelihood: str = "identity",  # identity|spline|mlp
        spline_cfg: Optional[object] = None,
        mlp_cfg: Optional[object] = None,
        theta_mode: Literal["global", "per_batch", "per_sample"] = "global",
        theta_seed: int = 0,
        logit_scale: float = 1.0,
    ) -> None:
        super().__init__()
        assert x_dim >= 1, "x_dim must be >= 1"
        self.num_samples = int(num_samples)
        self.num_prior_tasks = int(num_prior_tasks)
        self.sample_num_prior_tasks = bool(sample_num_prior_tasks)
        self.min_num_prior_tasks = int(min_num_prior_tasks)
        self.max_num_prior_tasks = int(max_num_prior_tasks) if max_num_prior_tasks is not None else self.num_prior_tasks
        self.sequence_length = int(sequence_length)
        # 目标任务的上下文长度 T_ctx：未显式给定则默认等于 sequence_length
        self.context_length = int(context_length) if context_length is not None else int(sequence_length)
        # evidence = 目标段中“已观测”的点（只作条件）；thinking = 预留的思考槽位（不监督）
        self.num_evidence_tokens = int(num_evidence_tokens)
        self.num_thinking_tokens = int(num_thinking_tokens)
        # 必须至少留 1 个待预测点，否则没有监督信号
        assert self.num_evidence_tokens < self.context_length, "Evidence points must be less than total context length"
        if not (0 <= self.min_num_prior_tasks <= self.max_num_prior_tasks <= self.num_prior_tasks):
            raise ValueError(
                f"Invalid K sampling range [{self.min_num_prior_tasks}, {self.max_num_prior_tasks}] "
                f"for num_prior_tasks={self.num_prior_tasks}"
            )

        # 观测点 x 与权重 w 都是 x_dim 维
        self.x_dim = int(x_dim)
        self.x_mean = float(x_mean)
        self.x_std = float(x_std)

        # 权重先验：固定 mu/std，或在 [min,max] 上逐序列随机（本配置 w_mean∈[-8,8]）
        self.w_mean = float(w_mean)
        self.w_std = float(w_std)
        self.w_mean_min = w_mean_min
        self.w_mean_max = w_mean_max

        self.w_std_min = w_std_min
        self.w_std_max = w_std_max
        # 先验族（normal/laplace/student_t），可多族混合并给概率权重
        self.distribution_names = distribution_names
        self.distribution_probs = self._normalize_distribution_probs(distribution_probs)

        self.student_t_df = student_t_df
        self.student_t_df_list = student_t_df_list

        # add_task_ids=True 时 collator 额外返回 seg/task（模型需令 identity_dim=2）
        self.add_task_ids = bool(add_task_ids)
        # precompute=True 时仅预采样整张 w_bank，训练时按索引查表，不再现采
        self.precompute = bool(precompute)

        self.transform_name = transform_name
        self.transform_seed = transform_seed
        self.transform_resample = str(transform_resample).lower()
        self.transform_chunk_size = int(transform_chunk_size)
        self.transform = None  # may be None even when transform_name != identity if we resample later

        self.likelihood = str(likelihood).lower()
        self.spline_cfg = spline_cfg
        self.mlp_cfg = mlp_cfg
        self.theta_mode = theta_mode
        self.theta_seed = int(theta_seed)
        self.logit_scale = float(logit_scale)
        self._theta_global: Optional[Dict[str, Any]] = None

        if self.likelihood != "identity" and self.theta_mode == "global":
            g = torch.Generator(device="cpu").manual_seed(self.theta_seed)
            self._theta_global = init_f_theta(
                likelihood=self.likelihood,
                generator=g,
                spline_cfg=self.spline_cfg,
                mlp_cfg=self.mlp_cfg,
            )

        # flow 变换（作用在 w 上）的两种时机：
        #   dataset 级 —— 此处固定构造一次，整张 w_bank 共用同一变换
        #   batch/sample 级 —— 延迟到 collate_fn 中逐 batch / 逐样本重采样
        if self.transform_resample == "dataset":
            self.transform = self._create_transform()
        else:
            self.transform = None

        # 序列模板：所有样本共用，只构造一次（token 行 / seg / task / role / Y_PADDING）；
        # 布局规则唯一来源是 logistic_helpers.build_templates
        self._X_tpl, self._Y_tpl, self._seg_tpl, self._task_tpl, self._role_tpl = build_templates(
            K=self.num_prior_tasks,
            T=self.sequence_length,
            T_ctx=self.context_length,
            x_dim=self.x_dim,
            num_evidence_tokens=self.num_evidence_tokens,
            num_thinking_tokens=self.num_thinking_tokens,
            add_task_ids=self.add_task_ids,
        )

        # 可选：预采样整张 w_bank [N, K+1, D, 1]，训练时直接按索引查表（省算力、占内存）
        self.w_bank: Optional[torch.Tensor] = None
        w_bank_is_transformed = False
        if self.precompute:
            print("Precomputing w_bank...")
            w = self._sample_w_bank(num_samples=self.num_samples)          # [N, K+1, D, 1]
            # 仅当变换对整个数据集固定时才在此一次性施加；否则延迟到 collate_fn
            if self.transform is not None and self.transform_resample == "dataset":
                w = self._apply_transform_for_w_dataset(w)
                w_bank_is_transformed = True
            # 用 bf16 存储：减小内存占用，并缓解重尾先验极端值导致的溢出
            self.w_bank = w.to(dtype=w_bank_dtype).contiguous()
        else:
            print("Not precomputing w_bank...")

        # 真正的数据生成器：DataLoader 把“索引列表”交给它，按 batch 向量化合成
        # (X, Y, role) 或 (X, Y, seg, task, role)，数据生成发生在 worker 子进程里
        self.collate_fn: Callable = LogisticBatchCollator(
            w_bank=self.w_bank,
            K=self.num_prior_tasks,
            sample_num_prior_tasks=self.sample_num_prior_tasks,
            min_num_prior_tasks=self.min_num_prior_tasks,
            max_num_prior_tasks=self.max_num_prior_tasks,
            T=self.sequence_length,
            T_ctx=self.context_length,
            x_dim=self.x_dim,
            x_mean=self.x_mean,
            x_std=self.x_std,
            num_evidence_tokens=self.num_evidence_tokens,
            num_thinking_tokens=self.num_thinking_tokens,
            add_task_ids=self.add_task_ids,
            X_tpl=self._X_tpl,
            Y_tpl=self._Y_tpl,
            seg_tpl=self._seg_tpl,
            task_tpl=self._task_tpl,
            role_tpl=self._role_tpl,
            distribution_names=self.distribution_names,
            distribution_probs=self.distribution_probs,
            student_t_df=self.student_t_df,
            student_t_df_list=self.student_t_df_list,
            w_mean=self.w_mean,
            w_std=self.w_std,
            w_mean_min=self.w_mean_min,
            w_mean_max=self.w_mean_max,
            w_std_min=self.w_std_min,
            w_std_max=self.w_std_max,
            transform_name=self.transform_name,
            transform_resample=self.transform_resample,
            transform_seed=self.transform_seed,
            transform_chunk_size=self.transform_chunk_size,
            transform_module=self.transform,
            w_bank_is_transformed=w_bank_is_transformed,
            likelihood=self.likelihood,
            spline_cfg=self.spline_cfg,
            mlp_cfg=self.mlp_cfg,
            theta_mode=self.theta_mode,
            theta_seed=self.theta_seed,
            logit_scale=self.logit_scale,
            theta_global=self._theta_global,
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        # return only index; collate_fn builds full tensors for the batch
        # 不在这里返回张量：按 batch 向量化采样 w/x/y 远快于逐样本生成，
        # 也能让 num_workers 并行地做数据生成。
        return idx

    def _normalize_distribution_probs(self, distribution_probs: Optional[List[float]]) -> Optional[torch.Tensor]:
        # 把各族权重归一化成概率；返回 None 表示“在 distribution_names 上均匀抽样”
        if distribution_probs is None:
            return None
        if len(distribution_probs) != len(self.distribution_names):
            raise ValueError("distribution_probs must have the same length as distribution_names.")
        probs = torch.tensor(distribution_probs, dtype=torch.float64)
        if torch.any(probs < 0):
            raise ValueError("distribution_probs must be non-negative.")
        total = probs.sum()
        if total <= 0:
            raise ValueError("distribution_probs must sum to a positive value.")
        return (probs / total).to(torch.float32)

    def _create_transform(self) -> Optional[nn.Module]:
        # 用固定种子的生成器构造 flow 变换，保证 dataset 级变换可复现；
        # transform_name="identity" 时 make_transform 返回 None（不做变换）
        generator = None
        if self.transform_seed is not None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.transform_seed)
        return make_transform(self.transform_name, self.x_dim, generator=generator)

    def _sample_w_bank(self, num_samples: int) -> torch.Tensor:
        """
        Pre-sample w for all sequences: [N, K+1, D, 1]
        """
        # 每个序列独立采样 mu/std，再按先前指定的先验族抽 base，最后合成
        # w = base * std + mu。取 K+1 组是为让目标任务的权重也来自同一先验族，
        # 从而保证"目标任务是该先验族中一个未见过的新任务"。
        K = self.num_prior_tasks
        D = self.x_dim
        names = self.distribution_names
        num_families = len(names)

        # 步骤1：每条序列抽一个“共享均值” mu（标量，K+1 个任务与所有维度共用）
        if self.w_mean_min is not None and self.w_mean_max is not None:
            mu = torch.empty(num_samples, 1).uniform_(self.w_mean_min, self.w_mean_max)
        else:
            mu = torch.full((num_samples, 1), self.w_mean)

        # Per-sequence std  
        if self.w_std_min is not None and self.w_std_max is not None: 
            std = torch.empty(num_samples, 1).uniform_(self.w_std_min, self.w_std_max) 
        else:  
            std = torch.full((num_samples, 1), self.w_std)  


        # 步骤2：每条序列抽一个“共享标准差” std（见上方 w_std_min/max 分支）
        # 步骤3：为每条序列选一个先验族；可按 distribution_probs 加权混合
        #         （如 0.5*normal + 0.5*student_t）。
        if self.distribution_probs is not None:
            family_idx = torch.multinomial(self.distribution_probs, num_samples=num_samples, replacement=True)
        else:
            family_idx = torch.randint(low=0, high=num_families, size=(num_samples,))

        w = torch.empty(num_samples, K + 1, D, 1, dtype=torch.float32)

        for j, name in enumerate(names):
            mask = (family_idx == j)
            n_j = int(mask.sum().item())
            if n_j == 0:
                continue

            idx_j = mask.nonzero(as_tuple=True)[0]
            mu_j = mu[idx_j]  # [n_j, 1]
            std_j = std[idx_j]  # [n_j, 1]

            if name == "normal":
                base = torch.randn(n_j, K + 1, D, 1)
            elif name == "laplace":
                laplace = torch.distributions.Laplace(loc=0.0, scale=1.0)
                base = laplace.sample((n_j, K + 1, D, 1))
            elif name == "student_t":
                # Choose df per sequence from a discrete grid (preferred), or fall back to a single df.
                if self.student_t_df_list is not None and len(self.student_t_df_list) > 0:
                    df_choices = torch.tensor(self.student_t_df_list, dtype=torch.float32)
                    df_idx = torch.randint(low=0, high=df_choices.numel(), size=(n_j,))
                    df_sel = df_choices[df_idx]  # [n_j]
                elif self.student_t_df is not None:
                    df_sel = torch.full((n_j,), float(self.student_t_df), dtype=torch.float32)
                else:
                    raise ValueError("student_t_df_list or student_t_df must be provided.")

                base = torch.empty(n_j, K + 1, D, 1, dtype=torch.float32)
                inf_mask = torch.isinf(df_sel) | (df_sel >= 1e6)
                fin_mask = ~inf_mask
                if int(inf_mask.sum().item()) > 0:
                    base[inf_mask] = torch.randn(int(inf_mask.sum().item()), K + 1, D, 1)
                if int(fin_mask.sum().item()) > 0:
                    base[fin_mask] = _LogisticBatchCollator._sample_student_t(df_sel[fin_mask], (K + 1, D, 1))
            else:
                raise ValueError(f"Unsupported w distribution family: {name}")


            std_j_ = std_j.view(n_j, 1, 1, 1)
            mu_j_  = mu_j.view(n_j, 1, 1, 1)
            # 合成最终权重：w = base * std + mu
            # 同一序列的 K+1 个任务共享 mu/std，但 base 独立抽取，故各自的 w 两两不同
            w[idx_j] = base * std_j_ + mu_j_

        return w

    # 变换在 dataset 级固定时使用：对整张 w_bank 分块施加，避免一次性 OOM。
    def _apply_transform_for_w_dataset(self, w: torch.Tensor) -> torch.Tensor:
        """
        Apply transform to w in chunks to avoid OOM.
        Input:  [N, K+1, D, 1]
        Output: [N, K+1, D, 1]
        """
        assert w.ndim == 4 and w.shape[-2] == self.x_dim and w.shape[-1] == 1
        N = w.shape[0]
        w2 = w.view(-1, self.x_dim)  # [N*(K+1), D]

        with torch.no_grad():
            B = w2.size(0)
            chunk = self.transform_chunk_size
            if B > chunk:
                out = []
                for s in range(0, B, chunk):
                    e = min(s + chunk, B)
                    out.append(self.transform(w2[s:e]))
                w2 = torch.cat(out, dim=0)
            else:
                w2 = self.transform(w2)

        return w2.view(N, -1, self.x_dim, 1)


# ------------------------------------------------------------
# MultiTaskLogisticDataModule
# ------------------------------------------------------------


from typing import Optional, List
import pytorch_lightning as pl
from torch.utils.data import DataLoader
import torch


class MultiTaskLogisticDataModule(pl.LightningDataModule):
    """
    Lightning DataModule wrapper for MultiTaskSyntheticLogisticDataset.

    训练/验证集使用不同的 transform_seed（train_transform_seed / val_transform_seed），
    使验证集是"同一先验族下另一批随机任务"，而不是对训练样本的记忆。
    """

    def __init__(
        self,
        num_prior_tasks: int,
        sequence_length: int,
        x_dim: int,
        num_train_samples: int,
        num_val_samples: int,
        sample_num_prior_tasks: bool = False,
        min_num_prior_tasks: int = 0,
        max_num_prior_tasks: Optional[int] = None,
        context_length: int = None,
        num_evidence_tokens: int = 0,
        num_thinking_tokens: int = 0,
        batch_size: int = 32,
        num_workers: int = 4,
        distribution_names: List[str] = ["normal"],
        distribution_probs: Optional[List[float]] = None,
        transform_name: str = "identity",
        student_t_df: Optional[float] = None,
        student_t_df_list: Optional[List[float]] = None,
        w_mean: float = 0.0,
        w_std: float = 1.0,
        w_mean_min: Optional[float] = None,
        w_mean_max: Optional[float] = None,
        w_std_min: Optional[float] = None,
        w_std_max: Optional[float] = None,
        x_mean: float = 0.0,
        x_std: float = 1.0,
        add_task_ids: bool = False,
        transform_seed: Optional[int] = 122,
        # Optional split-specific transform seeds (override transform_seed)
        train_transform_seed: Optional[int] = None,
        val_transform_seed: Optional[int] = None,

        precompute: bool = True,                  # precompute w_bank only
        w_bank_dtype: str = "bfloat16",            
        transform_resample: str = "dataset",       # "dataset" (old) | "batch" | "sample"
        transform_chunk_size: int = 8192,

        # ---- optional harder likelihood f_theta applied to s = x@w ----
        likelihood: str = "identity",  # identity|spline|mlp
        spline_cfg: Optional[object] = None,
        mlp_cfg: Optional[object] = None,
        theta_mode: str = "global",  # global|per_batch|per_sample
        theta_seed: int = 0,
        logit_scale: float = 1.0,

        # ---- loader knobs ----
        pin_memory: bool = True,
        persistent_workers: bool = True,
        prefetch_factor: int = 4,
        drop_last: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["spline_cfg", "mlp_cfg"])
        self._spline_cfg = spline_cfg
        self._mlp_cfg = mlp_cfg

        self.train_dataset: Optional[MultiTaskSyntheticLogisticDataset] = None
        self.val_dataset: Optional[MultiTaskSyntheticLogisticDataset] = None

        # 训练/验证用不同变换种子：使验证集成为“同一先验族下另一批随机任务”，
        # 而非对训练样本的记忆；未单独指定时回退到公共的 transform_seed。
        self._train_transform_seed = int(train_transform_seed) if train_transform_seed is not None else self.hparams.transform_seed
        self._val_transform_seed = int(val_transform_seed) if val_transform_seed is not None else self.hparams.transform_seed

        # 把配置里的 dtype 字符串（如 "bfloat16"）映射为 torch.dtype；
        # w_bank 用 bf16 存储可防重尾先验极端值溢出。
        dtype_map = {
            "float16": torch.float16, "fp16": torch.float16,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float32": torch.float32, "fp32": torch.float32,
        }
        if isinstance(self.hparams.w_bank_dtype, str):
            key = self.hparams.w_bank_dtype.lower()
            if key not in dtype_map:
                raise ValueError(f"Unsupported w_bank_dtype='{self.hparams.w_bank_dtype}'. Options: {sorted(dtype_map)}")
            self._w_bank_dtype = dtype_map[key]
        else:
            self._w_bank_dtype = self.hparams.w_bank_dtype

    def setup(self, stage: Optional[str] = None) -> None:
        # 分别构造 train/val Dataset；w_bank 预计算发生在 Dataset.__init__ 中。
        # 若 num_train_samples 很大（如 1e7），这一步会占用可观内存（约数 GB）。
        common_args = dict(
            num_prior_tasks=self.hparams.num_prior_tasks,
            sample_num_prior_tasks=self.hparams.sample_num_prior_tasks,
            min_num_prior_tasks=self.hparams.min_num_prior_tasks,
            max_num_prior_tasks=self.hparams.max_num_prior_tasks,
            sequence_length=self.hparams.sequence_length,
            context_length=self.hparams.context_length,
            num_evidence_tokens=self.hparams.num_evidence_tokens,
            num_thinking_tokens=self.hparams.num_thinking_tokens,
            x_dim=self.hparams.x_dim,
            distribution_names=self.hparams.distribution_names,
            distribution_probs=self.hparams.distribution_probs,
            transform_name=self.hparams.transform_name,
            student_t_df=self.hparams.student_t_df,
            student_t_df_list=self.hparams.student_t_df_list,
            w_mean=self.hparams.w_mean,
            w_std=self.hparams.w_std,
            w_mean_min=self.hparams.w_mean_min,
            w_mean_max=self.hparams.w_mean_max,
            w_std_min=self.hparams.w_std_min,
            w_std_max=self.hparams.w_std_max,
            x_mean=self.hparams.x_mean,
            x_std=self.hparams.x_std,
            add_task_ids=self.hparams.add_task_ids,
            transform_resample=self.hparams.transform_resample,

            # new dataset knobs
            precompute=self.hparams.precompute,
            w_bank_dtype=self._w_bank_dtype,
            transform_chunk_size=self.hparams.transform_chunk_size,

            likelihood=self.hparams.likelihood,
            spline_cfg=self._spline_cfg,
            mlp_cfg=self._mlp_cfg,
            theta_mode=self.hparams.theta_mode,
            theta_seed=self.hparams.theta_seed,
            logit_scale=self.hparams.logit_scale,
        )

        if stage in (None, "fit"):
            self.train_dataset = MultiTaskSyntheticLogisticDataset(
                num_samples=self.hparams.num_train_samples,
                transform_seed=self._train_transform_seed,
                **common_args,
            )
            self.val_dataset = MultiTaskSyntheticLogisticDataset(
                num_samples=self.hparams.num_val_samples,
                transform_seed=self._val_transform_seed,
                **common_args,
            )

    def _make_loader(self, ds, shuffle: bool) -> DataLoader:
        assert ds is not None
        # collate_fn=ds.collate_fn 是关键：数据在子进程里按 batch 生成，num_workers
        # 越大吞吐越高；Linux 上 fork 后 w_bank 通过写时复制共享，通常不会成倍占内存。
        persistent = bool(self.hparams.persistent_workers) and self.hparams.num_workers > 0

        kwargs = dict(
            dataset=ds,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            pin_memory=bool(self.hparams.pin_memory),
            persistent_workers=persistent,
            prefetch_factor=self.hparams.prefetch_factor if self.hparams.num_workers > 0 else None,
            drop_last=(bool(self.hparams.drop_last) if shuffle else False),
            collate_fn=ds.collate_fn,  
        )
        if self.hparams.num_workers == 0:
            kwargs.pop("prefetch_factor", None)

        return DataLoader(**kwargs)

    def train_dataloader(self) -> DataLoader:
        # 训练集打乱顺序、丢弃不满 batch 的残批
        assert self.train_dataset is not None, "Call setup('fit') before requesting train_dataloader()."
        return self._make_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        # 验证集不打乱，保证指标稳定可复现
        assert self.val_dataset is not None, "Call setup('fit') before requesting val_dataloader()."
        return self._make_loader(self.val_dataset, shuffle=False)
