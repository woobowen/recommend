"""Bind each generated row to its canonical test item and frozen TFRecord coordinate."""
import hashlib
from pathlib import Path
import struct


def load_test_axis(binding, torch):
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    sid = torch.load(binding["sid"], map_location="cpu", weights_only=True)
    if tuple(sid.shape) != (4, binding["item_count"]):
        raise ValueError("Frozen SID shape differs from the bound catalog")
    sid_rows = sid.T.tolist()
    records = {}
    axis_digest = hashlib.sha256()
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    paths = sorted(path for path in binding["files"] if path.endswith(".tfrecord.gz"))
    for path in paths:
        dataset = tf.data.TFRecordDataset(path, compression_type="GZIP").with_options(options)
        for shard_row, raw in enumerate(dataset):
            fields = tf.train.Example.FromString(raw.numpy()).features.feature
            uid, = fields["user_id"].int64_list.value
            sequence = list(fields["sequence_data"].int64_list.value)
            if uid in records or len(sequence) < 2 or min(sequence) < 0 or max(sequence) >= len(sid_rows):
                raise ValueError(f"Invalid frozen test row for user {uid}")
            axis_digest.update(struct.pack(">qI", uid, len(sequence)))
            axis_digest.update(struct.pack(f">{len(sequence)}q", *sequence))
            target = sequence[-1]
            records[uid] = (len(records), Path(path).name, shard_row, target, sid_rows[target])
    if (len(records) != binding["expected_users"]
            or axis_digest.hexdigest() != binding["ordered_test_axis_sha256"]):
        raise ValueError("Frozen test-axis size or ordered digest differs")
    return records
