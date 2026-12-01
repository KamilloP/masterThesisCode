from utils.transformer_utils import transformer
from utils.tokenization_utils import coq

import tempfile
import subprocess
import json
from utils.tokenization_utils.coq import trim_text, run_coq_contents, create_tokenizer, parse_proof_json
import numpy as np
import torch as th
import pathlib
import argparse
import sys
import os

import hydra
from omegaconf import DictConfig, OmegaConf

import wandb
from contextlib import nullcontext

@hydra.main(version_base=None,
            config_path="conf",
            config_name="config")
def main(cfg: DictConfig):
    assert cfg.model.head_dim * cfg.model.num_heads == cfg.model.hidden_dim, "head_dim*num_heads != hidden_dim!"
    assert cfg.model.num_heads % cfg.model.num_kv_heads == 0, "num_heads % num_kv_heads != 0!"
    assert cfg.lr > 0, "lr <=0!"

    th.manual_seed(cfg.seed)
    if cfg.tokenizer.sentencepiece:
        tokenizer = create_tokenizer(src=cfg.tokenizer.prefix+".model", sentencepiece_tokenizer=True)    
        vocab_size = tokenizer.vocab_size()
    else:
        tokenizer = create_tokenizer(src=cfg.tokenizer.src, sentencepiece_tokenizer=False)
        vocab_size = len(tokenizer) # Note, that special tokens have been added. As a result we cannot use tokenizer.vocab_size.
    device = th.device(cfg.model.device)
    resp3 = coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=cfg.tokenizer.sentencepiece)
    resp2 = coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_2", sentencepiece=cfg.tokenizer.sentencepiece)
    resp1 = coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_1", sentencepiece=cfg.tokenizer.sentencepiece)
    print("Tokens for responses:", resp1, resp2, resp3)

    model = transformer.Transformer(
        vocab_size=vocab_size, 
        n_layers=cfg.model.n_layers, 
        hidden_dim=cfg.model.hidden_dim, 
        ff_dim=cfg.model.ff_dim, 
        num_heads=cfg.model.num_heads, 
        head_dim=cfg.model.head_dim,
        num_kv_heads=cfg.model.num_kv_heads,
        use_moe=cfg.model.use_moe,
        num_experts=cfg.model.num_experts,
        top_k=cfg.model.top_k,
        use_sliding_window_alternating=cfg.model.use_sliding_window_alternating,
        window_size=cfg.model.window_size
    ).to(device)
    model.load_state_dict(th.load(f"{cfg.model.path}.npz", map_location=device))
    model.eval()
    num_params = sum(p.numel() for p in model.parameters())
    print("Nr of model parameters:", num_params)

    # Creating seqence:
    with open(cfg.generation.file, "r") as f:
        contents = f.read()
    _, filename = run_coq_contents(contents, cfg.coq_filename)
    json_filename = filename + ".json.tokndump"
    with open(json_filename, "r") as file:
        file_contents = json.load(file)
    proof = file_contents["proofs"][-1]
    parsed = parse_proof_json(proof)
    tokes = tokenizer.encode(parsed)
    data_all = th.tensor(np.concatenate(tokes), device=device)
    print("All:", data_all)
    data_divided, max_found = coq.divide_sequence(
        data_all,
        resp3,
        6000
    )
    print("Max found:", max_found)
    for data in data_divided:
        print("Divided:", data)
    assert len(data_divided) > 0
    seq = data_divided[-1].long().unsqueeze(0) # TODO

    generated_beam = transformer.beam_search_generation(
        model, seq, cfg.generation.max_size, resp3, device, cfg.generation.nr_of_generated
    )
    generated_topk = transformer.topk_generation(
        model, seq, cfg.generation.max_size, resp3, device, cfg.generation.nr_of_generated, 20
    )
    generated_topp = transformer.topp_generation(
        model, seq, cfg.generation.max_size, resp3, device, cfg.generation.nr_of_generated, 0.2
    )
    with open(f"{cfg.generation.output_file}", "a") as f:
        f.write("beam: [")
        for g in generated_beam:
            f.write(f"{tokenizer.decode(g.tolist())},\n")
        f.write("]\n")
        f.write("topk: [")
        for g in generated_topk:
            f.write(f"{tokenizer.decode(g.tolist())},\n")
        f.write("]\n")
        f.write("topp: [")
        for g in generated_topp:
            f.write(f"{tokenizer.decode(g.tolist())},\n")
        f.write("]\n")


if __name__ == '__main__':
    sys.exit(main())
