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
            config_name="preprocess")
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

    input_root = pathlib.Path(cfg.input_folder)
    out_json_root = pathlib.Path(cfg.out_json_folder)
    out_encoded_root = pathlib.Path(cfg.out_encoded_folder)
    
    out_json_root.mkdir(parents=True, exist_ok=True)
    out_encoded_root.mkdir(parents=True, exist_ok=True)

    counter_json = 0
    counter_encoded = 0

    for file in input_root.rglob("*.v"):

        print(file)

        with file.open() as f:
            contents = f.read()

        _, filename = run_coq_contents(contents, cfg.coq_filename)

        src = pathlib.Path(filename + ".json.tokndump")

        if not src.exists():
            print("No json.tokendump!!!")
            continue

        dst = out_json_root / f"{counter_json:08d}.json.tokndump"

        shutil.move(src, dst)

        counter_json += 1

        with open(dst, "r") as file:
            file_contents = json.load(file)
        
        for j, proof in enumerate(file_contents["proofs"]):
            parsed = parse_proof_json(proof)
            tokes = tokenizer.encode(parsed)
            data_all = th.tensor(np.concatenate(tokes), device="cpu")
            th.save(
                {
                    "tokens": data_all
                },
                out_encoded_root / f"{counter_encoded:08d}_encoding.npz"
            )
            counter_encoded += 1

    print("Generated", counter_json, "files")
    print("Number of proofs:", counter_encoded)


if __name__ == "__main__":
    main()