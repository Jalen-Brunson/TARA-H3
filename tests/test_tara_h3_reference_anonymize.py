import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tara_h3'))
import minimax_h3_reference_anonymize as anon


def test_blur_only_inside_mask():
    torch.manual_seed(0)
    img = torch.rand(3, 64, 48, 3)
    mask = torch.zeros(1, 64, 48); mask[:, 16:48, 12:36] = 1
    out = anon.anonymize(img, mask, blur=6, feather=0)
    assert out.shape == img.shape
    torch.testing.assert_close(out[:, :8, :4], img[:, :8, :4])  # far from the mask: unchanged
    inside = out[:, 24:40, 18:30]
    assert inside.std() < img[:, 24:40, 18:30].std() * 0.5  # detail removed inside


def test_mask_per_frame_and_short_mask_extends():
    img = torch.rand(5, 32, 32, 3)
    mask = torch.zeros(2, 16, 16); mask[1] = 1
    out = anon.anonymize(img, mask, blur=4, feather=0)
    torch.testing.assert_close(out[0], img[0])
    assert not torch.allclose(out[4], img[4])  # last mask repeats
