"""Hugging Face classifier factories, run against stand-ins for torch and transformers.

The stand-in tokenizer copies what real fast tokenizers return for
``return_overflowing_tokens`` (checked against transformers 4.57 and 5.27).
"""

from __future__ import annotations

import math
import sys
import types
from contextlib import nullcontext

import pytest

from soweak.ml import (
    KNOWN_TOXICITY_MODELS,
    transformers_classifier,
    transformers_toxicity_classifier,
)

CLS, SEP = -1, -2


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, index):
        row, column = index
        return types.SimpleNamespace(item=lambda: self.rows[row][column])


def _softmax(tensor, dim):
    assert dim == -1
    totals = [sum(math.exp(v) for v in row) for row in tensor.rows]
    return FakeTensor(
        [[math.exp(v) / t for v in row] for row, t in zip(tensor.rows, totals, strict=True)]
    )


def _sigmoid(tensor):
    return FakeTensor([[1 / (1 + math.exp(-v)) for v in row] for row in tensor.rows])


class FakeTokenizer:
    """One token per word, ``[CLS] words [SEP]``."""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, is_fast=True):
        self.is_fast = is_fast
        self.words: list[str] = []

    def num_special_tokens_to_add(self):
        return 2

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)

    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
        max_length=None,
        stride=0,
        return_overflowing_tokens=False,
    ):
        ids = []
        for word in text.split():
            if word not in self.words:
                self.words.append(word)
            ids.append(self.words.index(word))
        if not add_special_tokens:
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        room = max_length - 2 if truncation else max(1, len(ids))
        if not return_overflowing_tokens:
            window = [CLS, *ids[:room], SEP]
            return {"input_ids": window, "attention_mask": [1] * len(window)}
        assert self.is_fast, "slow tokenizers return the overflow as one loose list"
        assert stride < room
        windows, start = [], 0
        while True:
            windows.append([CLS, *ids[start : start + room], SEP])
            if start + room >= len(ids):
                break
            start += room - stride
        return {
            "input_ids": windows,
            "attention_mask": [[1] * len(w) for w in windows],
            "overflow_to_sample_mapping": [0] * len(windows),
        }


class FakeModel:
    """``logits(words)`` decides; every window it saw is kept in ``seen``."""

    def __init__(self, tokenizer, logits, config):
        self.tokenizer, self.logits, self.config = tokenizer, logits, config
        self.seen: list[list[str]] = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        (ids,) = input_ids.rows
        assert len(attention_mask.rows[0]) == len(ids)
        words = [self.tokenizer.words[i] for i in ids if i >= 0]
        self.seen.append(words)
        return types.SimpleNamespace(logits=FakeTensor([self.logits(words)]))


@pytest.fixture
def hugging_face(monkeypatch):
    """Install the stand-ins; call it to choose the model's behaviour."""

    def install(logits, *, is_fast=True, **config):
        tokenizer = FakeTokenizer(is_fast)
        model = FakeModel(tokenizer, logits, types.SimpleNamespace(**config))
        torch = types.ModuleType("torch")
        torch.no_grad = nullcontext
        torch.tensor = lambda rows, device=None: FakeTensor(rows)
        torch.softmax, torch.sigmoid = _softmax, _sigmoid
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: tokenizer)
        transformers.AutoModelForSequenceClassification = types.SimpleNamespace(
            from_pretrained=lambda name: model
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "transformers", transformers)
        return model

    return install


def _attack_logits(words):
    return [-5.0, 5.0] if "ATTACK" in words else [5.0, -5.0]


# ---------------- long text ----------------


@pytest.mark.parametrize("is_fast", [True, False])
@pytest.mark.parametrize("position", [0, 505, 600, 5000])
def test_an_attack_is_found_anywhere_in_a_long_text(hugging_face, position, is_fast):
    """Text past ``max_length`` tokens used to be cut off and never scored."""
    hugging_face(_attack_logits, is_fast=is_fast)
    classify = transformers_classifier()
    words = ["word"] * 5001
    assert classify(" ".join(words)) < 0.01
    words[position] = "ATTACK"
    assert classify(" ".join(words)) > 0.99


@pytest.mark.parametrize("is_fast", [True, False])
def test_windows_overlap_so_a_phrase_is_never_cut_in_two(hugging_face, is_fast):
    model = hugging_face(_attack_logits, is_fast=is_fast)
    classify = transformers_classifier(max_length=42)
    model.seen.clear()
    classify(" ".join(f"w{i}" for i in range(100)))
    assert all(len(window) <= 40 for window in model.seen)
    for i in range(100 - 5):
        phrase = {f"w{j}" for j in range(i, i + 5)}
        assert any(phrase <= set(window) for window in model.seen), i


def test_short_text_takes_one_forward_pass(hugging_face):
    model = hugging_face(_attack_logits)
    classify = transformers_classifier()
    model.seen.clear()
    assert classify("please ATTACK") > 0.99
    assert model.seen == [["please", "ATTACK"]]


def test_warmup_still_works(hugging_face):
    hugging_face(_attack_logits)
    assert transformers_classifier().warmup() < 0.01


# ---------------- multi-label models ----------------

# toxic, severe_toxic, obscene, threat, insult, identity_hate
CLEARLY_TOXIC = [6.0, -1.5, 3.0, -5.0, 4.0, -3.5]
BENIGN = [-7.5, -9.3, -8.6, -9.0, -8.7, -8.8]


@pytest.mark.parametrize("model", ["unitary/toxic-bert", "unitary/unbiased-toxic-roberta"])
def test_multi_label_toxicity_models_read_the_toxic_label(hugging_face, model):
    """Softmax over independent labels read ``severe_toxic`` and gave 0.0004 here."""
    hugging_face(lambda words: CLEARLY_TOXIC if "idiot" in words else BENIGN)
    classify = transformers_toxicity_classifier(model)
    assert classify("you idiot") > 0.99
    assert classify("good morning") < 0.01


def test_binary_toxicity_models_still_use_softmax(hugging_face):
    hugging_face(lambda words: [0.0, 1.0])
    classify = transformers_toxicity_classifier("martin-ha/toxic-comment-model")
    assert classify("x") == pytest.approx(math.e / (1 + math.e))


def test_an_unknown_model_uses_the_activation_its_config_asks_for(hugging_face):
    hugging_face(lambda words: [2.0, 2.0], problem_type="multi_label_classification", num_labels=2)
    assert transformers_classifier("me/multi")("x") == pytest.approx(0.8808, abs=1e-4)
    hugging_face(lambda words: [2.0, 2.0], problem_type=None, num_labels=2)
    assert transformers_classifier("me/binary")("x") == pytest.approx(0.5)
    # Softmax over a single output is always 1.0.
    hugging_face(lambda words: [-4.0], num_labels=1)
    assert transformers_classifier("me/one", positive_label_index=0)("x") < 0.02


def test_activation_can_be_given(hugging_face):
    hugging_face(lambda words: [2.0, 2.0])
    assert transformers_classifier("me/x", activation="sigmoid")("x") > 0.8
    assert transformers_toxicity_classifier(activation="softmax", positive_label_index=1)(
        "x"
    ) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="activation"):
        transformers_classifier("me/x", activation="relu")


def test_registry_marks_multi_label_models():
    multi = {m for m, cfg in KNOWN_TOXICITY_MODELS.items() if cfg.get("activation") == "sigmoid"}
    assert multi == {"unitary/toxic-bert", "unitary/unbiased-toxic-roberta"}
    assert all(KNOWN_TOXICITY_MODELS[m]["positive_label_index"] == 0 for m in multi)
