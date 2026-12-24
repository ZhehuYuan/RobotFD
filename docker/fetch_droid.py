"""Download droid_100 (100 episodes of DROID, 2 GB, no account) and keep only the end-effector paths.

Usage: python3 docker/fetch_droid.py <data>/droid        (standard library only)
Writes one x,y,z text file per episode, from the feature steps/observation/cartesian_position.
"""
import os
import struct
import sys
import urllib.request

BASE = "https://storage.googleapis.com/gresearch/robotics/droid_100/1.0.0/r2d2_faceblur-train.tfrecord"
KEY = b"steps/observation/cartesian_position"
SHARDS = 31


def varint(buf, pos):
    shift = value = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, pos


def messages(buf, pos, end):
    """Start and end of the length-delimited fields of a protobuf message."""
    while pos < end:
        tag, pos = varint(buf, pos)
        kind = tag & 7
        if kind == 2:
            size, pos = varint(buf, pos)
            yield pos, pos + size
            pos += size
        elif kind == 0:
            pos = varint(buf, pos)[1]
        elif kind in (1, 5):
            pos += 8 if kind == 1 else 4
        else:
            raise ValueError(f"unexpected wire type {kind}")


def episodes(data):
    """The path (list of x, y, z) of every tf.train.Example in a TFRecord file."""
    pos = 0
    while pos < len(data):
        size = struct.unpack_from("<Q", data, pos)[0]
        buf = memoryview(data)[pos + 12:pos + 12 + size]
        pos += size + 16
        for features in messages(buf, 0, size):
            for entry in messages(buf, *features):
                key, feature = messages(buf, *entry)
                if buf[key[0]:key[1]] != KEY:
                    continue
                raw = b"".join(bytes(buf[a:b]) for lst in messages(buf, *feature) for a, b in messages(buf, *lst))
                values = struct.unpack(f"<{len(raw) // 4}f", raw)
                yield [values[k:k + 3] for k in range(0, len(values), 6)]


def main():
    folder = sys.argv[1]
    os.makedirs(folder, exist_ok=True)
    count = 0
    for shard in range(SHARDS):
        with urllib.request.urlopen(f"{BASE}-{shard:05d}-of-{SHARDS:05d}", timeout=120) as src:  # nosec B310 - https
            data = src.read()
        for number, path in enumerate(episodes(data)):
            with open(os.path.join(folder, f"ep_{shard:05d}_{number:02d}.txt"), "w", encoding="ascii") as out:
                out.writelines(",".join(repr(c) for c in p) + "\n" for p in path)
            count += 1
        print(f"file {shard + 1} of {SHARDS}, {count} paths", flush=True)


if __name__ == "__main__":
    main()
