import pytest
import torch

from ftk.model import Llama, LlamaConfig

TINY = LlamaConfig(vocab=1000, hidden=256, inter=704, layers=2, heads=8, kv_heads=2)


def _loss_and_grads(kernels, ids, labels):
    torch.manual_seed(0)
    m = Llama(TINY, kernels).cuda()
    loss = m(ids, labels)
    loss.backward()
    return loss.item(), {n: p.grad for n, p in m.named_parameters()}


@pytest.mark.parametrize("kernels", ["ours", "ours_cuda"])
def test_ours_matches_eager_loss_and_grads(kernels):
    torch.manual_seed(1)
    ids = torch.randint(0, TINY.vocab, (2, 64), device="cuda")
    labels = torch.randint(0, TINY.vocab, (2, 64), device="cuda")
    loss_e, g_e = _loss_and_grads("eager", ids, labels)
    loss_o, g_o = _loss_and_grads(kernels, ids, labels)
    assert abs(loss_o - loss_e) / abs(loss_e) < 1e-4
    for name in g_e:
        rel = ((g_o[name] - g_e[name]).norm() / g_e[name].norm()).item()
        assert rel < 1e-3, (name, rel)
