import pathlib
import shutil
import uuid

from utils.tokenization_utils.coq import run_coq_contents, parse_proof_json
from utils.tokenization_utils import coq

import hydra
from omegaconf import DictConfig
import torch as th
import numpy as np

import json


@hydra.main(version_base=None,
            config_path="conf",
            config_name="check_encoded")
def main(cfg: DictConfig):
    if cfg.tokenizer.sentencepiece:
        if cfg.tokenizer.spm_create_dataset:
            coq.create_joint_json_data(cfg.input_folder, cfg.tokenizer.src, tmp_file=cfg.coq_filename)
        if cfg.tokenizer.spm_train_from_dataset:
            coq.train_sentencepiece_tokenizer(cfg.tokenizer.src, vocab_size=cfg.tokenizer.spm_size, model_prefix=cfg.tokenizer.prefix)
        tokenizer = coq.create_tokenizer(src=cfg.tokenizer.prefix+".model", sentencepiece_tokenizer=True)    
        # coq.SPTokenizer("tokenizers/coq_sp.model")
        # vocab_size = tokenizer.vocab_size()
    else:
        tokenizer = coq.create_tokenizer(src=cfg.tokenizer.src, sentencepiece_tokenizer=False)
        # vocab_size = len(tokenizer)
    device = th.device(cfg.model.device)


    sample = th.load(cfg.encoded_file)
    data_all = sample["tokens"].to(device)
    data_divided, max_found = coq.divide_sequence(
        data_all,
        coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=cfg.tokenizer.sentencepiece), 
        cfg.model.skip_size
    )
    print(f"Encoded file divided into {len(data_divided)} pieces.")
    for data in data_divided:
        data = data.long().unsqueeze(0).to(device) # Shape: (1, seq_len)
        mask = coq.compute_mask(tokenizer, data, device, sentencepiece=cfg.tokenizer.sentencepiece) # From TOKEN_RESPONSE_2 to TOKEN_RESPONSE_3. 
        # Note, that mask has dtype=float type and shape (1,seq)
        sum_ = mask.sum()
        print(f"Mask sum: {sum_}, out of {mask.shape[1]}")
        print("Whole sequence shape:", data.shape)
        if data.shape[1] <= cfg.model.skip_size and sum_.item() > 0:
            print("Found one proper:", data.shape[1])
            print(mask)
            print([tokenizer.sp.id_to_piece(d) for d in data.view(-1).cpu().tolist()])
            current = []
            for i in range(data.shape[1]):
                if mask[0,i]:
                    current.append(data[0,i].item())
                elif len(current) > 0:
                    print(current)
                    print(tokenizer.decode(current))
                    current = []
            if len(current) > 0:
                print(tokenizer.decode(current))


if __name__ == "__main__":
    main()
