"""
A random two-layer model, its tokenizer and a toy task, built in memory in a second.

Used by `python nanoagentrl.py --smoke` and by the tests, so that every part of the trainer runs on
a CPU without a download. A random model cannot write JSON tool calls, so in the toy task any text
is a move: after the first turn the environment says "again", after the second it pays the share of
digits in both. The model has to learn to write digits and to end its turns.
"""

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from nanoagentrl import Env

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ 'user' if m.role == 'tool' else m.role }}\n"
    "{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class Digits(Env):
    question = "digits"

    def __init__(self, seed: int, split: str = "train") -> None:
        self.turn, self.total = 0, 0.0

    def step(self, text: str) -> tuple[list[str], float]:
        self.turn += 1
        self.total += sum(c in "0123456789" for c in text) / max(len(text), 1)
        return (["again"], 0.0) if self.turn == 1 else ([], self.total / 2)


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    corpus = ["0123456789 abcdefghijklmnopqrstuvwxyz\n", "system user assistant digits again " * 9]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=64, special_tokens=special))
    return PreTrainedTokenizerFast(
        tokenizer_object=bpe, eos_token=special[2], pad_token=special[0], chat_template=TEMPLATE
    )


def tiny_model():
    tok = tiny_tokenizer()
    config = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=False,
        initializer_range=0.2,  # wide enough for LoRA to reach a peaked output distribution
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config), tok
