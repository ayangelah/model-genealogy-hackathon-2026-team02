import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from genealogy.loading import attach_ancestry


@pytest.fixture
def tiny_model():
    # Real Transformers model and tokenizer, built entirely offline.
    torch.manual_seed(0)
    torch.set_num_threads(1)
    vocab = {word: i for i, word in enumerate(["[UNK]", "the", "cat", "sat", "dog"])}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=len(vocab), n_layer=1, n_head=1, n_embd=8, n_positions=16)
    )
    return model, tokenizer


@pytest.fixture
def save_model(tiny_model):
    model, tokenizer = tiny_model

    def save(path, ancestry=None):
        if ancestry is None:
            if hasattr(model.config, "model_ancestry"):
                del model.config.model_ancestry
        else:
            attach_ancestry(model, ancestry)
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        return str(path)

    return save
