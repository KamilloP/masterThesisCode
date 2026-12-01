import pathlib
import shutil
import uuid

# from utils.tokenization_utils.coq import run_coq_contents, parse_proof_json
from utils.tokenization_utils import coq

import hydra
from omegaconf import DictConfig
import torch as th
import numpy as np

import json

def read_proofs_and_separate(filename_input, cfg, tokenizer, device):
    # I have modified this to also save number of proof steps with given token length
    prefix = ""
    prefix_fixed = ""
    mid = ""
    L = 150
    counter = np.zeros(L+1)
    with open(filename_input, "r", encoding="utf-8") as file:
        lines = file.readlines() # With '\n' as the last line 

    nr_of_proofs = 0
    nr_of_steps = 0
    i = 0
    while i < len(lines):
        if "Proof." in lines[i]:
            nr_of_proofs += 1
            mid = lines[i] # '\n' is already at the end
            i += 1

            while i < len(lines):
                mid += lines[i] # '\n' is already at the end
                if "Qed." in lines[i] or "Defined." in lines[i]:
                    break
                i += 1
            # Analyze this one proof:
            _, filename = coq.run_coq_contents(prefix + mid, cfg.coq_filename)
            src = pathlib.Path(filename + ".json.tokndump")
            if not src.exists():
                print("No json.tokendump!!!")
                continue
            with open(src, "r") as file:
                file_contents = json.load(file)
            proof = file_contents["proofs"][-1]
            parsed = coq.parse_proof_json(proof)
            tokes = tokenizer.encode(parsed)
            data_all = th.tensor(np.concatenate(tokes), device=device)
            data = data_all.long().unsqueeze(0).to(device)
            mask = coq.compute_mask(tokenizer, data, device, sentencepiece=cfg.tokenizer.sentencepiece)
            current = []
            for j in range(data.shape[1]):
                if mask[0,j]:
                    current.append(data[0,j].item())
                elif len(current) > 2:
                    # We ignore <response_3> and <response_2> special tokens
                    prefix_fixed += tokenizer.decode(current[1:-1]) + "\n"
                    nr_of_steps += 1
                    length_of_step = len(current)
                    if length_of_step > L:
                        length_of_step = L
                    counter[length_of_step] += 1
                    current = []
            if len(current) > 2:
                prefix_fixed += tokenizer.decode(current[1:-1]) + "\n"
                nr_of_steps += 1

            prefix += mid
            mid = ""
        else:
            prefix_fixed += lines[i]
            prefix += lines[i]
        i += 1
    return nr_of_proofs, nr_of_steps, prefix_fixed, prefix, counter

@hydra.main(version_base=None,
            config_path="conf",
            config_name="separate_proof_steps")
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
    device = th.device("cpu")
    # glob over dataset. Save somewhere
    input_root = pathlib.Path(cfg.input_folder)
    output_root = pathlib.Path(cfg.output_folder)
    output_root.mkdir(parents=True, exist_ok=True)
    file_counter = 0
    total_nr_of_proofs = 0
    total_nr_of_steps = 0
    L = 150
    counter = np.zeros(L+1)
    for file in input_root.rglob("*.v"):
       nr_of_proofs, nr_of_steps, fixed, original, counter_curr = read_proofs_and_separate(file, cfg, tokenizer, device) # changed
       counter += counter_curr
       total_nr_of_proofs += nr_of_proofs
       total_nr_of_steps += nr_of_steps
       with open(cfg.output_folder+f"/{file_counter:08d}.v", "w") as out_file:
           out_file.write(fixed)
       file_counter += 1
    print("Nr of steps in total: ", total_nr_of_steps)
    print("Nr of proofs in total: ", total_nr_of_proofs)
    print("Nr of files: ", file_counter)
    np.save("steps_lengths.npy", counter)

if __name__ == "__main__":
    main()
