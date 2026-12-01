import torch as th
import torch.nn.functional as F
from typing import Optional, Callable
from utils.transformer_utils.transformer import (
    RotaryPositionalEmbedding, 
    calculate_attention, 
    calculate_sliding_attention, 
    Transformer, 
    GroupedQueryAttention, 
    SWAttention, 
    MixtureOfExperts, 
    train,
    eval_fn,
    get_dist_after_with_temp_and_topp,
    generate,
    token_choice_adv
)

import numpy as np
from tqdm import tqdm
import functools

#################################################################################
# Utility

def generate_recursive(n_first, vocab_size, next_prob):
    assert 0 < vocab_size
    initial = np.random.randint(0, vocab_size, n_first)
    coeffs = np.random.randint(0, vocab_size, n_first)

    return initial, coeffs, vocab_size, next_prob

class SeqGen:
    """
    For generating recurrent sequences with stochastically repeating terms.
    """
    def __init__(self, initial, coeffs, size, next_prob):
        assert len(coeffs) == len(initial)
        self.initial = initial
        self.coeffs = coeffs
        self.size = size
        self.next_prob = next_prob

        self.current = initial

    def __iter__(self):
        return self

    def __next__(self):
        if np.random.random() < self.next_prob:
          new = self.current[-1] + 1
        else:
          new = (self.current @ self.coeffs)

        new %= self.size
        self.current = np.append(self.current, new)[1:]

        return new

    def __key(self):
        return (tuple(self.initial), tuple(self.coeffs), self.size, self.next_prob)

    def __hash__(self):
        return hash(self.__key())

    def __eq__(self, other):
        if isinstance(other, SeqGen):
            return self.__key() == other.__key()


def generate_dataset(gen_factory, seq_len, num_entries, exclude = []):
    """
    For generating datasets with num_entries elements each
    of length seq_len.

      gen_factory is a procedure that returns
        instance of SeqGen when called.

      seq_len is the length of the sequence to generate.

      num_entries is the number of sequences to generate.

      exclude is the set of sequences that aren't to be used in training
    """
    entries = []
    generators = []
    for e in range(num_entries):
        while True:
          seq_gen = gen_factory()
          if seq_gen in exclude:
              continue

          seq = []
          for s in range(seq_len + 1):
              seq.append(next(seq_gen))

          break

        generators.append(seq_gen)
        entries.append(seq)
    data = th.tensor(entries, dtype=th.long)
    x = data[:, :seq_len]
    y = data[:, 1:]       # we predict next token
    return th.utils.data.TensorDataset(x, y), set(generators)

def example_generator(gen):
    """
      A procedure that returns a representation of
      a single data entrance.
    """
    def example_gen():
        return SeqGen(*gen())
    return example_gen

#################################################################################

def test_training_and_generating():
    print("Should achieve 80 percent easily:")
    BATCH_SIZE = 128
    SEQ_LEN = 64


    VOCAB_SIZE = 7
    NEXT_PROB = .1
    INITIAL = 2


    DEVICE = th.device("cpu") # can be also cpu
    PERM_EXAMPLE_GENERATOR = example_generator(lambda: generate_recursive(INITIAL, VOCAB_SIZE, NEXT_PROB))


    TEST_DATASET, generators = generate_dataset(
        gen_factory=PERM_EXAMPLE_GENERATOR, seq_len=SEQ_LEN, num_entries=1000)
    TRAIN_DATASET, _ = generate_dataset(
        gen_factory=PERM_EXAMPLE_GENERATOR, seq_len=SEQ_LEN, num_entries=10000, exclude=generators)


    TRAIN_LOADER = th.utils.data.DataLoader(
        TRAIN_DATASET, batch_size=BATCH_SIZE)
    TEST_LOADER = th.utils.data.DataLoader(TEST_DATASET, batch_size=BATCH_SIZE)

    model = Transformer(
        vocab_size=VOCAB_SIZE, n_layers=4, hidden_dim=64, ff_dim=128, num_heads=4, head_dim=16
    )
    model.to(DEVICE)
    optimizer = th.optim.AdamW(model.parameters(), lr=0.01)
    train(
        model=model,
        optimizer=optimizer,
        dataloader=TRAIN_LOADER,
        eval_fn=functools.partial(
            eval_fn,
            dataloader=TEST_LOADER,
        ),
        num_epochs=8
    )
    print("Generation example:")
    print(generate(model, th.tensor([[1]]), 10))
    input_data = th.ones((1, SEQ_LEN-10), dtype=int) * 2
    print(generate(model=model, input=input_data, gen_length=SEQ_LEN - input_data.shape[-1], token_choice=functools.partial(token_choice_adv, top_p=0.5, t=0.1)))