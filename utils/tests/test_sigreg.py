import torch

from stwm_utils.sigreg import SIGReg, effective_rank


def test_sigreg_separates_gaussian_from_collapse():
    torch.manual_seed(0)
    reg = SIGReg(num_proj=256)
    gauss = torch.randn(4, 256, 32)
    collapsed = torch.ones(4, 256, 32) * 0.3 + 0.01 * torch.randn(4, 256, 32)
    stretched = torch.randn(4, 256, 32) * torch.linspace(0.05, 3, 32)
    g, c, s = reg(gauss).item(), reg(collapsed).item(), reg(stretched).item()
    assert g < s < c
    assert c > 20 * g  # a Gaussian batch sits at the finite-sample noise floor (about 1)


def test_sigreg_is_differentiable():
    z = torch.randn(2, 64, 16, requires_grad=True)
    SIGReg(num_proj=32)(z * 0.1).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_effective_rank():
    torch.manual_seed(0)
    assert effective_rank(torch.randn(2000, 16)) > 14
    v = torch.randn(2000, 1) @ torch.randn(1, 16)
    assert effective_rank(v) < 1.5
