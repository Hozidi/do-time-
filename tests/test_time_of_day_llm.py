"""CPU checks for the time-of-day language-model agents, with a tiny random model and tokenizer built offline."""
import os
import tempfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from causal_worlds import time_of_day_world as w  # noqa: E402
from causal_worlds.time_of_day_llm import (certify, answer_token_ids, evaluate, intervene, intervention_probe, render,  # noqa: E402
                                           summarise_probe, train_grpo)


def tiny(path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    rng = np.random.default_rng(0)
    corpus = []
    for robust in (False, True):
        x = w.sample_training(60, robust, rng)
        corpus += [render(x, i) + (" yes" if i % 2 else " no") for i in range(60)]
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus * 5, trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>"],
                                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path


def test_prompt_reads_like_a_ward_record():
    x = w.sample(3, w.TEST_REGIMES[0], np.random.default_rng(1))
    p = render(x, 0)
    assert p.count("clock A") == 4 and p.endswith("Answer:") and "08:00, 17:00 and 21:00" in p
    gone = w.sample(2, w.Regime("x", window="missing"), np.random.default_rng(1))
    assert "sensor 1" not in render(gone, 0)


def test_intervention_moves_only_what_it_says():
    x = w.sample(50, w.TEST_REGIMES[0], np.random.default_rng(2))
    y = intervene(x, "clocks", [0, 1, 2, 3], 3.0)
    assert np.allclose(w.circ(y["clocks"] - x["clocks"]), 3.0) and np.allclose(y["cort"], x["cort"])
    z = intervene(x, "body", None, 0.0)
    assert np.allclose(z["cort"], x["cort"]) and np.allclose(z["temp"], x["temp"])


def test_grpo_evaluate_and_probe_run_on_a_tiny_model():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    with tempfile.TemporaryDirectory() as d:
        path = tiny(os.path.join(d, "tiny"))
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path)
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                                 task_type="CAUSAL_LM"))
        ids = answer_token_ids(tok)
        saved = []
        opts = dict(lr=1e-3, batch=4, group=4, micro_batch=4, steps=3, warmup=1, seed=0, max_minutes=5,
                    ckpt_minutes=0.0, log_every=1)
        st = train_grpo(model, tok, ids, True, opts, "cpu", lambda s: None, checkpoint=lambda s: saved.append(s["step"]))
        assert st["step"] == 3 and len(st["curve"]) == 3 and saved
        st2 = train_grpo(model, tok, ids, True, dict(opts, steps=4), "cpu", lambda s: None, state=st)
        assert st2["step"] == 4                                  # resumes where it stopped
        res = evaluate(model, tok, ids, "cpu", 6, 0, regimes=w.TEST_REGIMES[:2])
        assert set(res) == {w.TEST_REGIMES[0].name, w.TEST_REGIMES[1].name} and "majority vote" in res[w.TEST_REGIMES[0].name]
        assert "always no" in res[w.TEST_REGIMES[0].name]
        st3 = train_grpo(model, tok, ids, True, dict(opts, steps=5, balanced=True, collapse_guard=True), "cpu",
                         lambda s: None, state=st2)
        assert st3["step"] == 5 and not st3.get("collapsed")     # the guard waits for step 20
        st4 = train_grpo(model, tok, ids, True, dict(opts, steps=7, objective="outcome"), "cpu", lambda s: None,
                         state=st3)
        assert st4["step"] == 7 and all(-1.0 <= c[0] <= 1.0 for c in st4["curve"][-2:])
        pr = intervention_probe(model, tok, ids, "cpu", 6, 0)
        s = summarise_probe(pr)
        assert "all four clocks (the server)" in s["agent"] and "robust Bayes" in s
        try:                                                                              # world 2, true gate
            w.set_world(2)
            assert "12 hours ago" in render(w.sample(1, w.TEST_REGIMES[0], np.random.default_rng(0)), 0)
            ok, rows = certify(model, tok, ids, "cpu", 3, 1, 8, 0.03, {}, "aware")
            assert set(rows) == {k for k, _ in w.TRAIN_FAMILY}
        finally:
            w.set_world(1)


def test_full_agent_run_resumes_and_respects_the_cost_cap():
    from causal_worlds.time_of_day_run import run_agent
    with tempfile.TemporaryDirectory() as d:
        path = tiny(os.path.join(d, "tiny"))
        opts = dict(model=path, lr=1e-3, batch=4, group=4, micro_batch=4, steps=2, warmup=1, max_minutes=5.0,
                    ckpt_minutes=0.0, log_every=1, entropy=0.0, lora_r=4, lora_targets=["q_proj", "v_proj"],
                    eval_n=6, eval_seed=1, eval_mb=8, probe_n=6, probe_seed=2, cap=100.0,
                    wards="normal|server +3 h (four clocks wrong)")
        out = os.path.join(d, "run", "robust_s0")
        r1 = run_agent("robust", 0, out, opts, True, "cpu", 1e-6)
        assert r1["steps"] == 2 and set(r1["error_pct"]) == {"normal", "server +3 h (four clocks wrong)"}
        assert r1["probe_follow_at_3h"] and "agent" in r1["probe_follow_at_3h"]
        r2 = run_agent("robust", 0, out, dict(opts, steps=3), True, "cpu", 1e-6)     # carries on, re-tests nothing
        assert r2["steps"] == 3 and r2["attempts"] == 2
        import torch
        st = torch.load(os.path.join(out, "state.pt"), weights_only=False)
        torch.save(dict(st, collapsed=True), os.path.join(out, "state.pt"))
        r3 = run_agent("robust", 0, out, dict(opts, steps=6), True, "cpu", 1e-6)     # a collapsed agent is not retrained
        assert r3["steps"] == 3 and r3["stopped_by"] == "collapsed"
        cont = os.path.join(d, "run2", "robust_s0")                                   # continue it in a new run
        r4 = run_agent("robust", 0, cont, dict(opts, steps=5, init_from=out, server_share=0.5), False, "cpu", 1e-6)
        assert r4["steps"] == 5 and set(r4["error_pct"]) == set(r1["error_pct"])
        assert torch.load(os.path.join(cont, "state.pt"), weights_only=False)["restart_at"] == 3
        assert torch.load(os.path.join(out, "state.pt"), weights_only=False)["step"] == 3       # the original is untouched
        gated = run_agent("robust", 0, os.path.join(d, "run3", "robust_s0"),
                          dict(opts, steps=6, init_from=out, gate_every=2, gate_n=4), True, "cpu", 1e-6)
        assert gated["gate_last"] is not None and set(gated["gate_last"]["rows"]) == {k for k, _ in w.TRAIN_FAMILY}
        if not gated["certified_at_step"]:                                                # a tiny model won't pass
            assert gated["steps"] == 6 and not os.listdir(os.path.join(d, "run3", "robust_s0", "probe"))
        poor = run_agent("clean", 0, os.path.join(d, "run", "clean_s0"), dict(opts, cap=0.0), False, "cpu", 1.0)
        assert poor["steps"] == 0 and poor["stopped_by"] == "cost cap"
