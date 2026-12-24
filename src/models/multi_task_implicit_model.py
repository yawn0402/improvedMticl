"""
多任务版本的隐式上下文学习模型（论文 MT-ICL 的训练模块）。

在基类 `ImplicitInContextLearner` 之上补充两点：
1. 兼容两种 batch 结构：(x, y, role_ids) 与 (x, y, seg_ids, task_ids, role_ids)；
2. 只在 role 为 ROLE_PREDICTION 的位置计算损失——先验任务与目标任务的观测点
   只作为条件输入，真正被监督的只有目标任务的待预测点。
"""
import torch
import pytorch_lightning as pl
from src.models.implicit_model_new import ImplicitInContextLearner
from src.data.multi_task_logistic_regression import ROLE_PREDICTION
class MultiTaskImplicitInContextLearner(ImplicitInContextLearner):
    """
    A multi-task version of the implicit in-context learning model.
    """
    def __init__(self, *args, **kwargs):
        # learning_rate 来自 YAML，可能是 int（如 0），统一转 float，
        # 避免下游 LR 调度器因类型不一致而报错。
        if 'learning_rate' in kwargs:
            kwargs['learning_rate'] = float(kwargs['learning_rate'])
        super().__init__(*args, **kwargs)
    
    def _unpack_batch(self, batch: tuple):
        """
        Minimal helper so we can handle (x,y) or (x,y,seg_ids,task_ids) seamlessly.
        Returns (x, y, seg_ids, task_ids) where seg_ids/task_ids may be None.

        实际返回 5 元组 (x, y, seg_ids, task_ids, role_ids)：
        - 长度为 3 的 batch：collator 只给了 (x, y, role_ids)，seg/task 为 None，
          模型输入只拼接 x 与"移位后的 y"；
        - 长度为 5 的 batch：额外带 seg/task id，用于标识"这是第几个先验任务"。
          注意：此时要求模型配置里的 identity_dim > 0，否则输入通道数会对不上。
        """
        x, y, seg_ids, task_ids, role_ids = None, None, None, None, None
        if len(batch) == 3:
            x, y, role_ids = batch
        elif len(batch) == 5:
            x, y, seg_ids, task_ids, role_ids = batch
        else:
            raise ValueError(f"Unexpected batch format of length {len(batch)}")
        return x, y, seg_ids, task_ids, role_ids

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        x, y, seg_ids, task_ids, role_ids = self._unpack_batch(batch)

        model_input, targets = self._prepare_input_sequence(x, y, seg_ids, task_ids)

        output1, output2, _ = self(model_input)

        # role_ids 形状 [B, L]；ROLE_PREDICTION 标记目标任务的待预测点。
        # 只在这些位置监督：先验任务与已观测点不贡献 loss。
        loss_mask = (role_ids == ROLE_PREDICTION)
        loss_mask = loss_mask.unsqueeze(-1).expand_as(targets)
        
        output1_masked = output1[loss_mask]
        targets_masked = targets[loss_mask]

        if output1_masked.numel() == 0:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        if self.hparams.task_type == 'regression':
            output2_masked = output2[loss_mask]
            loss = self.gaussian_nll_loss(output1_masked, output2_masked, targets_masked)
            self.log('train_nll_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        else:  # classification
            loss = self.binary_cross_entropy_loss(output1_masked, targets_masked)
            self.log('train_bce_loss', loss, on_step=True, on_epoch=True, prog_bar=True)

        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int):
        x, y, seg_ids, task_ids, role_ids = self._unpack_batch(batch)

        model_input, targets = self._prepare_input_sequence(x, y, seg_ids, task_ids)
        output1, output2, _ = self(model_input)

        # 与 training_step 使用同一掩码，保证 val_loss 与 train_loss 口径一致。
        loss_mask = (role_ids == ROLE_PREDICTION)
        loss_mask = loss_mask.unsqueeze(-1).expand_as(targets)

        output1_masked = output1[loss_mask]
        targets_masked = targets[loss_mask]

        if output1_masked.numel() > 0:
            if self.hparams.task_type == 'regression':
                output2_masked = output2[loss_mask]
                loss = self.gaussian_nll_loss(output1_masked, output2_masked, targets_masked)
            else:  # classification
                loss = self.binary_cross_entropy_loss(output1_masked, targets_masked)

            self.log('val_loss', loss, on_epoch=True, prog_bar=True)
