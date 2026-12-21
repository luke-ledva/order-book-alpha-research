"""A raw file that is still being written (or was cut off) must not crash replay; the truncation is recorded."""
import gzip
import json

from obalpha import replay as rp


def test_truncated_gzip_tail_is_recorded_not_raised(tmp_path):
    p = tmp_path / "raw_x.jsonl.gz"
    good = [{"rx_ns": 1, "raw": "{}"}, {"rx_ns": 2, "raw": "{}"}]
    with gzip.open(p, "wt") as fh:
        for g in good:
            fh.write(json.dumps(g) + "\n")
    data = p.read_bytes()
    p.write_bytes(data[: len(data) - 8])  # cut the gzip stream before its end-of-stream trailer
    rp.TRUNCATED.clear()
    out = list(rp.iter_raw([p]))
    assert len(rp.TRUNCATED) == 1
    assert all(isinstance(rx, int) for rx, _ in out)
