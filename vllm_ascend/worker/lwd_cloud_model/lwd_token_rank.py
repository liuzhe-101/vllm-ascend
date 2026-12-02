# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Deterministic cloud-side token ranking for LWD rank replay."""

import torch


class LwdTokenRankEncoder:
    """Rank tokens by descending logit and then ascending token ID."""

    def __init__(self) -> None:
        self.vocab_ids: torch.Tensor | None = None

    def encode(
        self,
        logits: torch.Tensor,
        selected_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return deterministic ranks; rejected speculative slots get rank zero."""
        vocab_size = logits.shape[-1]
        if self.vocab_ids is None or self.vocab_ids.numel() != vocab_size or self.vocab_ids.device != logits.device:
            self.vocab_ids = torch.arange(
                vocab_size,
                device=logits.device,
                dtype=torch.int32,
            )
        selected_ids = selected_ids.to(torch.int32)
        valid = selected_ids != -1
        safe_ids = selected_ids.masked_fill(~valid, 0)
        selected_logits = logits.gather(1, safe_ids.unsqueeze(1).to(torch.int64))
        # Split the tie-break out of the `|` so each count becomes its own
        # reduction (one fewer (rows, vocab) bool intermediate on device);
        # int32 ids halve the index-comparison bandwidth. The two predicates
        # are mutually exclusive, so the sums add up to the original rank.
        ranks = (logits > selected_logits).sum(dim=1, dtype=torch.int32)
        ranks += ((logits == selected_logits) & (self.vocab_ids < safe_ids.unsqueeze(1))).sum(
            dim=1, dtype=torch.int32
        )
        return ranks.masked_fill(~valid, 0)
