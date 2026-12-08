"""Build a tiny random Qwen2-architecture model and a matching BPE tokenizer, offline, for CPU tests."""
import os

import numpy as np


def build_tiny_model(path: str, world=None, seed: int = 0) -> str:
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from causal_worlds import lcw_pilot_v2, Rollout
    from causal_worlds.text import make_sft_data, make_warmup_data
    world = world or lcw_pilot_v2()
    corpus = [e["text"] for tier in ("full", "partial", "minimal") for goal in (False, True)
              for e in make_sft_data(world, tier, list(world.shifts), "piO", 20, seed=1, goal=goal)]
    corpus += [e["text"] for e in make_warmup_data(world, 200, 0, True)]
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=700, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      tie_word_embeddings=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = Qwen2ForCausalLM(cfg)
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path
