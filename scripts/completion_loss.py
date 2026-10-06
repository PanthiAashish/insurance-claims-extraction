"""Causal language-model loss restricted to supervised completion positions."""


def completion_only_loss(model, inputs, num_items_in_batch=None):
    """Keep prompt context while avoiding vocabulary logits for masked tokens.

    Position i predicts the label at i+1. Qwen's logits_to_keep argument selects
    hidden-state positions before the vocabulary projection. The denominator
    includes all supervised tokens in the accumulation group when supplied by
    Trainer, preserving token-weighted gradient accumulation.
    """
    import torch
    from torch.nn import functional as F

    labels = inputs['labels']
    targets = labels[:, 1:]
    positions = targets.ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError('Batch has no supervised completion tokens.')
    model_inputs = {key: value for key, value in inputs.items()
                    if key not in ('labels', 'num_items_in_batch')}
    model_inputs.update(logits_to_keep=positions, use_cache=False, return_dict=True)
    outputs = model(**model_inputs)
    selected_targets = targets.index_select(1, positions)
    loss = F.cross_entropy(
        outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
        selected_targets.reshape(-1), ignore_index=-100, reduction='sum',
    )
    denominator = selected_targets.ne(-100).sum() if num_items_in_batch is None else num_items_in_batch
    denominator = torch.as_tensor(denominator, device=loss.device)
    if denominator.item() <= 0:
        raise ValueError('Supervised token count must be positive.')
    return loss / denominator, outputs
