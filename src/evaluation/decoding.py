"""Bounded greedy decoding; this is not a corpus quality metric."""

import torch


@torch.inference_mode()
def greedy_decode(model, source, *, bos_id=2, eos_id=3, pad_id=0, max_new_tokens=64):
    if max_new_tokens < 1 or max_new_tokens + 1 > model.max_length:
        raise ValueError("Generation must fit the model positional capacity")
    was_training = model.training
    model.eval()
    try:
        memory, src_mask = model.encode(source)
        output = torch.full((source.size(0), 1), bos_id, dtype=torch.long, device=source.device)
        finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
        for _ in range(max_new_tokens):
            logits = model.decode(output, memory, src_mask)[:, -1].clone()
            logits[:, [pad_id, bos_id]] = float("-inf")
            token = logits.argmax(-1)
            token = torch.where(finished, torch.full_like(token, pad_id), token)
            output = torch.cat((output, token[:, None]), dim=1)
            finished |= token.eq(eos_id)
            if finished.all():
                break
        return output
    finally:
        model.train(was_training)
