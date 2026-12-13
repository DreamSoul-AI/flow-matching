"""Small CPU checks for time residuals, CFG channel convention and update counts."""
import torch
from compare_progress import K, METHODS, geometry, local_check, sample, velocity


class Constant:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, t, y):
        self.calls += 1
        assert len(x) == len(y) == len(t)
        return torch.where((y < 1000)[:, None, None, None], torch.ones_like(x), torch.zeros_like(x))


class End:
    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return torch.arange(101).expand(len(x), -1)


def main():
    x0 = torch.zeros(3, 4, 1, 1)
    y = torch.arange(3)
    t, h = .25, 1 / K
    x = torch.tensor([.1, .25, .6])[:, None, None, None].expand_as(x0)
    delta, corr = geometry(x0, x, (1 - x) / (1 - t), t, h)
    torch.testing.assert_close(delta, torch.tensor([-.15, 0., .35]))
    torch.testing.assert_close(corr, torch.tensor([h / 2, 0., -h / 2]))
    assert all(torch.equal(a, torch.zeros(3)) for a in geometry(x0, x0, x0, t, h))
    v = velocity(Constant(), x0, t, y)
    assert (v[:, :3] == 1.5).all() and (v[:, 3] == 1).all()
    for method in METHODS:
        model, head = Constant(), End()
        z, trace, probes = sample(model, head, x0, y, method, torch.Generator().manual_seed(1))
        assert model.calls == 250 and head.calls == (249 if method == "per_step" else 0)
        assert torch.isfinite(z).all()
        if method in ("geometry", "euler"):
            torch.testing.assert_close(z, v, atol=1e-5, rtol=1e-5)
        if trace is not None:
            assert trace.shape == (250, 3, 2) and (trace[-1, :, 1] == 0).all()
        if probes:
            result = local_check(model, y, probes)
            assert result[:, :, 2:].abs().max() < 1e-5
            assert model.calls == K + 4 * len(probes)
    print("Geometry, degenerate direction, CFG, counts and constant flow passed")


if __name__ == "__main__":
    main()
