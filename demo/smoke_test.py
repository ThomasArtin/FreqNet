#!/usr/bin/env python3
"""Small end-to-end check for the demo pipeline."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from pipeline import STATE, find_checkpoint, find_jpeg_dir  # noqa: E402

RGB = find_checkpoint("rgb")
DCT = find_checkpoint("dct")


def main():
    data = find_jpeg_dir()
    STATE.configure(RGB, DCT, data, "cpu")
    status = STATE.status()
    assert status["ready"], status
    assert status["dataset"]["test_count"] == 10000, status["dataset"]
    classes = status["dataset"]["classes"]

    paths = STATE.index.files[:8]
    for path in paths:
        result = STATE.predict_file(path)
        truth = result["image"]["true_label"]
        assert truth in classes
        for branch in ("rgb", "dct"):
            prediction = result[branch]
            assert prediction["predicted"] in classes
            assert 0.0 <= prediction["confidence"] <= 1.0
            top5_sum = sum(item["prob"] for item in prediction["top5"])
            assert 0.0 < top5_sum <= 1.0 + 1e-5
            assert prediction["end_to_end_ms"] > 0
        expected_speedup = (
            result["rgb"]["end_to_end_ms"] / result["dct"]["end_to_end_ms"]
        )
        assert result["timing"]["speedup"] == expected_speedup
        assert result["rgb"]["decoded_image"].startswith("data:image/png;base64,")
        assert result["dct"]["y_heatmap"].startswith("data:image/png;base64,")
        assert result["dct"]["y_reconstructed"].startswith("data:image/png;base64,")

    try:
        STATE.index.resolve("../outside.jpg")
    except ValueError:
        pass
    else:
        raise AssertionError("path traversal was not rejected")

    print(f"ok: {len(paths)} images through both branches on {STATE.device}")


if __name__ == "__main__":
    main()
