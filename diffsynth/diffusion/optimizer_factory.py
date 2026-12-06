# SPDX-License-Identifier: Apache-2.0
"""Generic optimizer hook for ``launch_training_task_with_tensorboard``.

The default path reproduces the existing AdamW + ``ConstantLR`` behaviour
exactly.  A caller may pass ``optimizer_factory``; it receives the named
trainable parameters and returns ``(optimizer, scheduler_or_none)``.  This
module deliberately contains no parent experiment names, settings, or paths.
"""

import torch


def build_optimizer(
    model,
    *,
    learning_rate: float,
    weight_decay: float,
    optimizer_factory=None,
):
    """Return ``(optimizer, scheduler_or_none)`` for the training loop.

    ``optimizer_factory`` is the only extension point used by the parent.  When
    it is absent, the historical AdamW and constant LR construction is kept
    exactly (same arguments, same order).
    """

    if optimizer_factory is None:
        optimizer = torch.optim.AdamW(
            model.trainable_modules(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
        return optimizer, scheduler

    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        raise ValueError("no trainable parameters were found for the optimizer factory")
    return optimizer_factory(named_parameters)
