import torch

from freqnet import DCTLateConcatResNet
from freqnet.zigzag import ZIGZAG


def test_zigzag_is_a_permutation():
    assert sorted(ZIGZAG) == list(range(64))


def test_zigzag_matches_the_jpeg_standard():
    # first and last entries of the zigzag table in the JPEG standard, as row * 8 + column
    assert ZIGZAG[:10] == [0, 1, 8, 16, 9, 2, 3, 10, 17, 24]
    assert ZIGZAG[-4:] == [47, 55, 62, 63]


def test_first_k_is_the_low_frequency_corner():
    # the first 10 coefficients are the 4 lowest diagonals (row + column <= 3)
    assert all(index // 8 + index % 8 <= 3 for index in ZIGZAG[:10])


def make_inputs():
    torch.manual_seed(0)
    return torch.randn(2, 64, 4, 4), torch.randn(2, 64, 2, 2), torch.randn(2, 64, 2, 2)


def test_model_takes_all_64_coefficients_for_every_k():
    for k in (1, 3, 6, 10, 21, 36, 64):
        model = DCTLateConcatResNet(num_coefficients=k)
        assert model(*make_inputs()).shape == (2, 10)


def test_model_uses_only_the_first_k_coefficients():
    model = DCTLateConcatResNet(num_coefficients=10).eval()
    y, cb, cr = make_inputs()
    expected = model(y, cb, cr)

    # changing a coefficient the model should drop must not change the output
    dropped = ZIGZAG[10:]
    y2, cb2, cr2 = y.clone(), cb.clone(), cr.clone()
    for x in (y2, cb2, cr2):
        x[:, dropped] += 100
    assert torch.allclose(model(y2, cb2, cr2), expected)

    # changing a kept coefficient must change it
    y3 = y.clone()
    y3[:, ZIGZAG[0]] += 100
    assert not torch.allclose(model(y3, cb, cr), expected)


def test_full_model_keeps_the_same_weights_as_before():
    # num_coefficients=64 must stay loadable from the M2 checkpoints
    names = DCTLateConcatResNet().state_dict().keys()
    assert not any("keep" in name for name in names)
