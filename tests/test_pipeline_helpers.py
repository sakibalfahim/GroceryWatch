"""Pure helper checks that do not require weights."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.pipeline.audit import _gap_oos, _shelf_rows, pad_square


def test_pad_square_is_square():
    im = Image.new("RGB", (40, 20), (255, 0, 0))
    out = pad_square(im)
    assert out.size[0] == out.size[1] == 40


def test_shelf_rows_three_bands():
    h = 300
    boxes = np.array(
        [
            [10, 20, 40, 50],
            [10, 140, 40, 170],
            [10, 250, 40, 280],
        ],
        dtype=np.float32,
    )
    rows = _shelf_rows(boxes, h, n_rows=3)
    assert rows == [0, 1, 2]


def test_gap_oos_empty_and_sparse():
    flag, score = _gap_oos(np.zeros((0, 4)), 800, 600)
    assert flag is True
    assert score >= 0.9

    boxes = np.array([[0, 0, 50, 50], [700, 500, 780, 580]], dtype=np.float32)
    flag2, _ = _gap_oos(boxes, 800, 600)
    assert isinstance(flag2, (bool, np.bool_))
