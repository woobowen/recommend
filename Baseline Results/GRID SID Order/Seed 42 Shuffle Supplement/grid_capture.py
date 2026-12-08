"""Save exactly the candidates passed to the native GRID evaluator."""
import gzip
import hashlib
import json
from pathlib import Path


class Capture:
    def __init__(self, torch, path, test_axis):
        self.torch = torch
        self.stream = gzip.open(Path(path), "xt", encoding="utf8") if path else None
        self.identity = hashlib.sha256()
        self.row = 0
        self.users = set()
        self.test_axis = test_axis

    def close(self):
        if self.stream is not None:
            self.stream.close()

    def batch(self, model, batch, index, scores, candidates, labels):
        torch = self.torch
        inputs = batch[0]
        users = inputs.transformed_sequences["user_id"][:, 0].tolist()
        if hasattr(model, "_protocol_user_ids") and users != model._protocol_user_ids:
            raise ValueError("Model and capture disagree on user identities")
        masks = inputs.mask.reshape(len(users), -1, 4).bool()
        mappings = getattr(model, "protocol_last_permutation", None)
        if mappings is not None and mappings.shape != masks.shape:
            raise ValueError("Shuffle coordinates do not match the batch")
        # Match the native evaluator's independent topk calls, including ties.
        rankings = {str(k): torch.topk(scores, min(k, candidates.size(1)))[1].cpu().tolist()
                    for k in (5, 10)}
        exact_scores = scores.detach().contiguous().cpu().view(torch.uint8).reshape(len(users), -1)
        label_rows = labels.reshape(len(users), 4).tolist()
        mask_rows = masks.cpu().tolist()
        candidate_rows = candidates.tolist()
        input_ids = inputs.transformed_sequences["sequence_data"].reshape(len(users), -1, 4).tolist()
        for i, uid in enumerate(users):
            if uid in self.users:
                raise ValueError(f"Duplicate evaluation user {uid}")
            self.users.add(uid)
            source_row, source_shard, shard_row, target_item, canonical_sid = self.test_axis[uid]
            if label_rows[i] != canonical_sid:
                raise ValueError(f"Native target SID differs from the frozen target for user {uid}")
            record = {"row": self.row, "batch": index, "user_id": uid,
                      "source_row": source_row, "source_shard": source_shard,
                      "source_shard_row": shard_row, "target_item": target_item,
                      "target_sid": label_rows[i], "candidate_sid": candidate_rows[i],
                      "scores_hex": bytes(exact_scores[i].tolist()).hex(),
                      "score_dtype": str(scores.dtype),
                      "topk_indices": {k: ranks[i] for k, ranks in rankings.items()},
                      "history_sid": input_ids[i], "history_mask": mask_rows[i],
                      "permutation": None if mappings is None else mappings[i].tolist()}
            line = json.dumps(record, separators=(",", ":")) + "\n"
            self.identity.update(line.encode("utf8"))
            if self.stream is not None:
                self.stream.write(line)
            self.row += 1

    def run_step(self, model, original_step, batch, index):
        evaluator = model.evaluator
        calls = 0

        def observe(marginal_probs, generated_ids, labels, **kwargs):
            nonlocal calls
            evaluator(marginal_probs=marginal_probs, generated_ids=generated_ids, labels=labels, **kwargs)
            self.batch(model, batch, index, marginal_probs, generated_ids, labels)
            calls += 1

        model.evaluator = observe
        try:
            original_step(batch, index)
        finally:
            model.evaluator = evaluator
        if calls != 1:
            raise ValueError(f"Expected one native evaluator call, got {calls}")
