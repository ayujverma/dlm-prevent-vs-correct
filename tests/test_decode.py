import torch

from pvc.decode import cut_at_eos, finish, gumbel, pick


def reference_generate(model, x, prompt_len, steps_per_block, block_length):
    """LLaDA's published `generate` (greedy, low_confidence, no CFG), batch size 1."""
    for b in range((x.shape[1] - prompt_len) // block_length):
        start, end = prompt_len + b * block_length, prompt_len + (b + 1) * block_length
        n = int((x[:, start:end] == model.mask_id).sum())
        counts = [n // steps_per_block + (i < n % steps_per_block) for i in range(steps_per_block)]
        for i in range(steps_per_block):
            logits = model.logits(x, 0, x.shape[1])
            logits[..., model.mask_id] = -torch.inf
            masked = x == model.mask_id
            x0 = logits.argmax(-1)
            p = logits.softmax(-1).gather(-1, x0[..., None])[..., 0]
            p[:, end:] = -torch.inf
            conf = torch.where(masked, p, -torch.inf)
            _, idx = torch.topk(conf[0], counts[i])
            x[0, idx] = x0[0, idx]
    return x[0, prompt_len:].tolist()


def test_greedy_matches_llada_generate(random_net):
    x = torch.full((1, 5 + 96), random_net.mask_id)
    x[0, :5] = torch.arange(5)
    want = cut_at_eos(reference_generate(random_net, x.clone(), 5, 8, 32), random_net.eos_ids)
    got = finish(random_net, x, prompt_len=5, block=0, steps=8, block_length=32, tokens_per_step=4)
    assert got == [want]


def test_rows_do_not_affect_each_other(random_net):
    x = torch.full((3, 4 + 64), random_net.mask_id)
    x[:, :4] = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 3, 4]])
    kw = dict(prompt_len=4, block=0, steps=8, block_length=32, tokens_per_step=4, temperature=0.5)
    keys = [("a", 0), ("a", 1), ("a", 0)]
    together = finish(random_net, x, noise_keys=keys, **kw)
    alone = [finish(random_net, x[r : r + 1], noise_keys=[keys[r]], **kw)[0] for r in range(3)]
    assert together == alone == finish(random_net, x, noise_keys=keys, max_rows=2, **kw)
    assert together[0] == together[2] != together[1]


def test_gumbel_max_samples_the_tempered_distribution(random_net):
    logits = torch.tensor([0.0, 0.5, 1.0] + [-torch.inf] * 29).expand(20000, -1)
    tokens, conf = pick(logits, 0.5, gumbel(random_net, 20000, "k"))
    freq = torch.bincount(tokens, minlength=3)[:3] / 20000
    assert torch.allclose(freq, torch.tensor([0.0, 1.0, 2.0]).softmax(0), atol=0.015)
    assert torch.allclose(conf, logits[:, :3].softmax(-1).gather(-1, tokens[:, None])[:, 0])  # T=1 probability
