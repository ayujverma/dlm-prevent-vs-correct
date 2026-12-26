"""The adapters around the official PIG and Measured Coupling code, checked against that code's own entry points.

They need the official repositories (PVC_OFFICIAL), and use a small random LLaDA with the real hidden size, which
PIG's adapter requires.
"""

import copy

import numpy as np
import pytest
import torch

from pvc.baselines import MC_ROUNDS, MC_TAU, Official
from pvc.branch import measured_drops

MASK, V, W, PROMPT = 990, 1000, 32, 20


@pytest.fixture(scope="module")
def scorer(official, tmp_path_factory):
    import sys

    sys.path.insert(0, str(official / "pig"))
    from pig.backbones.llada import LLaDAConfig, LLaDAModelLM

    config = LLaDAConfig(d_model=4096, n_heads=32, n_kv_heads=32, n_layers=1, mlp_hidden_size=64, vocab_size=V,
                         embedding_size=V, mask_token_id=MASK, eos_token_id=991, pad_token_id=991, max_sequence_length=512,
                         block_type="llama", block_group_size=1, activation_type="silu", rope=True, layer_norm_type="rms",
                         attention_layer_norm=False, include_bias=False, include_qkv_bias=False, weight_tying=False,
                         alibi=False, flash_attention=False, init_device="cpu", input_emb_norm=False, scale_logits=False,
                         rope_theta=500000.0, rms_norm_eps=1e-5, architectures=["LLaDAModelLM"])
    model = LLaDAModelLM(config, init_params=False).float()
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            soft = "q_proj" in name or "k_proj" in name  # attention spread out, so every token affects every other
            p.fill_(1.0) if "norm" in name else p.normal_(0, 0.01 if soft else 0.04)
    path = tmp_path_factory.mktemp("llada")
    model.save_pretrained(path)
    return Official(official, path, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def state():
    """A block that starts at canvas position 32, after the easy set has been committed."""
    rng = np.random.default_rng(0)
    x = torch.full((PROMPT + 96,), MASK)
    x[: PROMPT + W] = torch.tensor(rng.integers(0, 900, PROMPT + W))
    easy = {W + j: int(rng.integers(0, 900)) for j in (0, 5, 6, 20)}
    return x, easy, [(W + 9, [W + j for j in (7, 8, 10, 11)]), (W + 21, [W + j for j in (18, 19, 22, 23)])]


def test_pig_readout_equals_what_its_own_decoder_sees(scorer, monkeypatch):
    """Run PIG's generate, record what its selection rule is given each round, and recompute it from the tokens."""
    import pig.llada

    monkeypatch.setattr(pig.llada, "MASK_ID", MASK)
    rounds, prompt = [], list(range(PROMPT))

    def rule(r):
        rounds.append(copy.deepcopy(r))
        return pig.confidence_order(r.cand, r.conf)[:4]

    dec = scorer.decoder
    states, real = [], dec._read
    monkeypatch.setattr(dec, "_read", lambda cur, lo, hi: (states.append(cur.clone()), real(cur, lo, hi))[1])
    dec.generate(prompt, rule, pig.llada.Geometry("block", W), canvas=64)
    monkeypatch.setattr(dec, "_read", real)
    previous = None
    for cur, r in list(zip(states, rounds))[:5]:
        got = scorer._read(cur, PROMPT, MASK, previous)
        previous = got["attention"]
        assert np.array_equal(got["D"], r.D) and np.array_equal(got["H"], r.H) and np.array_equal(got["conf"], r.conf)


def test_pig_signals_read_the_right_entries(scorer, state):
    x, easy, targets = state
    out = scorer.pig_signals(x, easy, PROMPT, MASK, targets)
    before = scorer._read(x, PROMPT, MASK, None)
    after_x = x.clone()
    for p, token in easy.items():
        after_x[PROMPT + p] = token
    D = scorer._read(after_x, PROMPT, MASK, before["attention"])["D"]
    for (i, hood), s in zip(targets, out):
        assert s["pig_out"] == pytest.approx(sum(D[n, i] for n in hood), rel=1e-5)  # row = receiver, column = source
        assert s["pig_in"] == pytest.approx(sum(D[i, n] for n in hood), rel=1e-5)
        mu = sum(max(abs(before["D"][i, j]), abs(before["D"][j, i])) for j in easy)
        assert s["pig_price"] == scorer.tables["confidence"](before["conf"][i], mu)


def test_measured_coupling_score_equals_its_own_decision(scorer, state):
    x, easy, targets = state
    x = x.clone()
    for p, token in easy.items():
        x[PROMPT + p] = token
    block = (PROMPT + W, PROMPT + 2 * W)
    local = [(i - W, [j - W for j in hood]) for i, hood in targets]
    out = scorer.mc_signals(x, block, MASK, local)
    in_block = torch.zeros_like(x, dtype=torch.bool)
    in_block[block[0] : block[1]] = True
    trace = []
    model = scorer.decoder.model
    scorer.mc.get_transfer_index_mf(model(x[None]).logits, (in_block & (x == MASK))[None], x[None], tau=MC_TAU, R=MC_ROUNDS,
                                    coupling="oracle_signed", model=model, trace=trace)
    q = dict(zip(trace[0]["pos"], trace[0]["q"]))
    for (i, _), s in zip(local, out):
        assert torch.tensor(s["mc_score"]).sigmoid().item() == pytest.approx(q[block[0] + i], abs=1e-5)


def test_measured_coupling_influence_equals_a_direct_measurement(scorer, state):
    x, easy, targets = state
    x = x.clone()
    for p, token in easy.items():
        x[PROMPT + p] = token
    block, model = (PROMPT + W, PROMPT + 2 * W), scorer.decoder.model
    local = [(i - W, [j - W for j in hood]) for i, hood in targets]
    out = scorer.mc_signals(x, block, MASK, local)
    with torch.no_grad():
        base = model(x[None]).logits[0, block[0] : block[1]]
        for (i, hood), s in zip(local, out):
            y = x.clone()
            y[block[0] + i] = base[i].argmax()
            seen = model(y[None]).logits[0, block[0] : block[1]]
            assert s["mc_out"] == pytest.approx(measured_drops(base, seen, hood)["margin_drop"], abs=1e-3)
            assert abs(s["mc_out"]) > 0.01  # the check would pass trivially on zeros
