import tempfile
import subprocess
import json
import os
from pathlib import Path
import torch as th
import numpy as np
import sentencepiece as spm

from transformers import AutoTokenizer

import sys

########################################################
# Interaction with coq
########################################################

def trim_text(text: str, line_num: int, char_num: int) -> str:
    lines = text.splitlines(keepends=True)

    if line_num >= len(lines):
        return text

    return ''.join(lines[:line_num]) + lines[line_num][:char_num]

# `eval $(opam env)` required
def run_coq_contents(contents: str, file_name=None) -> dict:
    """
    Writes contents to file_name file and runs COQ.
    If file_name is None, then creates temporary file.
    Returns json data format of internal COQ state description and file_name (useful if tmp file).
    `eval $(opam env)` required.
    """
    if file_name is None:
        tmpfile = tempfile.NamedTemporaryFile(mode="w", suffix=".v" ,delete=False)
        tmpfile.write(contents)
        tmpfile.close()
        file_name = tmpfile.name
    else:
        Path(os.path.dirname(file_name)).mkdir(parents=True, exist_ok=True)
        with open(f"{file_name}", "w") as file:
            file.write(contents)

    subprocess.run(
        ["fcc", "--plugin=coq-lsp.plugin.tokenizer", file_name]
    )

    with open(f"{file_name}.json.tokndump", "r") as file:
        data = json.load(file)

    return data, file_name

####################################################
# Tokenization part
####################################################

def to_special_token(s: str):
    return f"<{s}>"

def special_tokens_dictionary():
    return {
        # Special tokens, and what is between them:

        "TOKEN_CONST_1": to_special_token("CONST_1"),
        # const name
        "TOKEN_CONST_2": to_special_token("CONST_2"),
        # const type
        "TOKEN_CONST_3": to_special_token("CONST_3"),

        "TOKEN_RESPONSE_1": to_special_token("RESPONSE_1"),
        # goals
        "TOKEN_RESPONSE_2": to_special_token("RESPONSE_2"),
        # textual response
        "TOKEN_RESPONSE_3": to_special_token("RESPONSE_3"),

        "TOKEN_GOAL_1": to_special_token("GOAL_1"),
        # hypotheses
        "TOKEN_GOAL_2": to_special_token("GOAL_2"),
        # goal type
        "TOKEN_GOAL_3": to_special_token("GOAL_3"),

        "TOKEN_HYP_1": to_special_token("HYP_1"),
        # hypothesis name
        "TOKEN_HYP_2": to_special_token("HYP_2"),
        # hypothesis type
        "TOKEN_HYP_3": to_special_token("HYP_3"),

        "TOKEN_STATE_IN_PROGRESS": to_special_token("STATE_IN_PROGRESS"),
        "TOKEN_STATE_SUBPROOF_COMPLETE": to_special_token("STATE_SUBPROOF_COMPLETE"),
        "TOKEN_STATE_PROOF_COMLPETE_ADMITTED": to_special_token("STATE_SUBPROOF_COMPLETE_ADMITTED"), # I cannot find it in data...
        "TOKEN_STATE_PROOF_COMLPETE": to_special_token("STATE_PROOF_COMPLETE")
    }

# sum of inner list lengths in list of pairs of lists
def stack_len(stack: list[list[list]]):
    sum = 0
    for s in stack:
        assert(len(s) == 2)
        sum += len(s[0])
        sum += len(s[1])
    return sum

def parse_proof_json(proof: dict):
    out = []
    
    d = special_tokens_dictionary()
    for const in proof["consts"]:
        out.append(d["TOKEN_CONST_1"])
        out.append(const["name"])
        out.append(d["TOKEN_CONST_2"])
        out.append(const["of_type"])
        out.append(d["TOKEN_CONST_3"])

    for resp in proof["responses"]:
        out.append(d["TOKEN_RESPONSE_1"])

        if len(resp["goals"]) > 0:
            out.append(d["TOKEN_STATE_IN_PROGRESS"])
        elif stack_len(resp["goals_other"]["stack"]) > 0:
            out.append(d["TOKEN_STATE_SUBPROOF_COMPLETE"])
        elif len(resp["goals_other"]["given_up"]) > 0:
            out.append(d["TOKEN_STATE_PROOF_COMLPETE_ADMITTED"])
        else:
            out.append(d["TOKEN_STATE_PROOF_COMLPETE"])

        for goal in resp["goals"]:
            out.append(d["TOKEN_GOAL_1"])
            for hyp in goal["hyps"]:
                out.append(d["TOKEN_HYP_1"])
                out.append(hyp["names"][0])
                out.append(d["TOKEN_HYP_2"])
                out.append(hyp["of_type"])
                out.append(d["TOKEN_HYP_3"])
            out.append(d["TOKEN_GOAL_2"])
            out.append(goal["of_type"])
            out.append(d["TOKEN_GOAL_3"])
        out.append(d["TOKEN_RESPONSE_2"])
        if resp["response_type"] != ["Empty"]:
            out.append(resp["response"])
            out.append(d["TOKEN_RESPONSE_3"])


    return out

def create_joint_json_data(input_folder, output_file, tmp_file="tmp/out.v"):
    Path(os.path.dirname(output_file)).mkdir(parents=True, exist_ok=True)
    root = Path(f"{input_folder}")
    for file in root.rglob("*.v"):
        print(f"Analyze: {file.name}")
        with file.open("r") as f:
            contents = f.read()
        _, filename = run_coq_contents(contents, tmp_file)
        with open(filename+".json.tokndump", "r") as f:
            out = f.read()
        with open(output_file, "a+") as f:
            f.write(out)

def train_sentencepiece_tokenizer(input, vocab_size=3000, model_prefix="coq_sp"):
    d = special_tokens_dictionary()
    vals = list(d.values())
    assert len(vals) == len(set(vals)), f"special tokens dictionary has duplicates, list size: {len(vals)}, nr of different: {len(set(vals))}, list: {vals}"
    Path(os.path.dirname(model_prefix)).mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=input,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=-1,
        eos_id=-1,
        user_defined_symbols=list(d.values())
    )

class SPTokenizer:
    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)

    def encode(self, text):
        return self.sp.encode(text, out_type=int)

    def decode(self, ids):
        return self.sp.decode(ids)

    def vocab_size(self):
        return self.sp.get_piece_size()


def create_tokenizer(src="gpt2", sentencepiece_tokenizer=False):
    """
    If sentencepiece_tokenizer=False, then we use HuggingFace Tokenizer from src.
    Otherwise we use Sentencepiece tokenizer from src file.
    IMPORTANT REMARK: sentencepiece tokenizer must be trained beforehand.
    """
    if sentencepiece_tokenizer:
        return SPTokenizer(src)
    d = special_tokens_dictionary()
    tokenizer = AutoTokenizer.from_pretrained(
        src,
        extra_special_tokens = {
            "CONST_1": d["TOKEN_CONST_1"],
            "CONST_2": d["TOKEN_CONST_2"],
            "CONST_3": d["TOKEN_CONST_3"],
            "RESPONSE_1": d["TOKEN_RESPONSE_1"],
            "RESPONSE_2": d["TOKEN_RESPONSE_2"],
            "RESPONSE_3": d["TOKEN_RESPONSE_3"],
            "GOAL_1": d["TOKEN_GOAL_1"],
            "GOAL_2": d["TOKEN_GOAL_2"],
            "GOAL_3": d["TOKEN_GOAL_3"],
            "HYP_1": d["TOKEN_HYP_1"],
            "HYP_2": d["TOKEN_HYP_2"],
            "HYP_3": d["TOKEN_HYP_3"],
            "STATE1": d["TOKEN_STATE_IN_PROGRESS"],
            "STATE2": d["TOKEN_STATE_SUBPROOF_COMPLETE"],
            "STATE3": d["TOKEN_STATE_PROOF_COMLPETE_ADMITTED"],
            "STATE4": d["TOKEN_STATE_PROOF_COMLPETE"],
        }
    )
    tokenizer.model_max_length = int(1e30)
    return tokenizer

def find_token_nr(tokenizer, name, sentencepiece=False):
    d = special_tokens_dictionary()
    input = d[name]
    if sentencepiece:
        return tokenizer.sp.piece_to_id(input)
    return tokenizer.encode(input)[0]

def compute_mask(tokenizer, tokens, device, from_="TOKEN_RESPONSE_2", to_="TOKEN_RESPONSE_3", sentencepiece=False):
    assert len(tokens.shape) == 2
    assert tokens.shape[0] == 1
    first = find_token_nr(tokenizer, from_, sentencepiece=sentencepiece)
    last = find_token_nr(tokenizer, to_, sentencepiece=sentencepiece)
    start = (tokens == first).to(device).int()
    end = (tokens == last).to(device).int()
    mask = (th.cumsum(start, dim=1) > th.cumsum(end, dim=1)).to(device)
    mask |= (tokens == last).to(device)
    mask = mask.float()
    return mask

def divide_sequence(seq, special_token, max_size):
    assert len(seq.shape) == 1
    positions = th.where(seq == special_token)[0].tolist()
    chunks = []

    start = 0
    for pos in positions:
        chunks.append(seq[start:pos + 1])
        start = pos + 1

    if start < seq.shape[0]:
        chunks.append(seq[start:])

    res = []
    current = th.empty(0, dtype=seq.dtype, device=seq.device)

    max_found = 0

    for chunk in chunks:
        if current.shape[0] + chunk.shape[0] <= max_size:
            current = th.cat((current, chunk)).to(seq.device)
        else:
            if current.shape[0] > 0:
                res.append(current)
                max_found = max(max_found, current.shape[0])

            current = chunk

    if current.shape[0] > 0:
        res.append(current)
        max_found = max(max_found, current.shape[0])

    return res, max_found

def find_nr_of_proofs_and_steps_in_last_proof(filename, tokenizer, resp3, device, debug=False):
    with open(filename, "r") as f:
        contents = f.read()
    out, filename = run_coq_contents(contents, filename)
    if out["error_count"] > 0:
        if debug:
            print(f"error_count: {out['error_count']}", file=sys.stderr)
        return -1, 0, 0, None
    json_filename = filename + ".json.tokndump"
    with open(json_filename, "r") as file:
        file_contents = json.load(file)
    nr_of_proofs = len(file_contents["proofs"])
    if nr_of_proofs == 0:
        return -2, 0, 0, None
    proof = file_contents["proofs"][-1]
    parsed = parse_proof_json(proof)
    tokes = tokenizer.encode(parsed) # sentencepiece
    data_all = th.tensor(np.concatenate(tokes), device=device)
    num_steps = th.sum(data_all == resp3).item()
    return 0, nr_of_proofs, num_steps, data_all

def find_reward(tokenizer, generated, filename, sentencepiece, device, error_rw=-1000, progress_rw=-1, subproof_rw=200, 
        proof_rw=1000, proof_admitted_rw=100, debug=False):
    assert len(generated) > 0
    resp1 = find_token_nr(tokenizer, "TOKEN_RESPONSE_1", sentencepiece=sentencepiece)
    resp2 = find_token_nr(tokenizer, "TOKEN_RESPONSE_2", sentencepiece=sentencepiece)
    resp3 = find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=sentencepiece)
    st_progress = find_token_nr(tokenizer, "TOKEN_STATE_IN_PROGRESS", sentencepiece=sentencepiece)
    st_subproof_complete = find_token_nr(tokenizer, "TOKEN_STATE_SUBPROOF_COMPLETE", sentencepiece=sentencepiece)
    st_proof_complete = find_token_nr(tokenizer, "TOKEN_STATE_PROOF_COMLPETE", sentencepiece=sentencepiece)
    st_proof_admitted = find_token_nr(tokenizer, "TOKEN_STATE_PROOF_COMLPETE_ADMITTED", sentencepiece=sentencepiece)

    rewards = th.zeros(len(generated), device=device)
    rewards[-1] = error_rw # Will change it if no error
    if generated[-1] != resp3:
        # Error, bad step
        if debug:
            print("Last token is not <RESPONSE_3>", file=sys.stderr)
        return rewards, None
    text_generated = tokenizer.decode(generated[:-1]).strip()
    if not text_generated:
        if debug:
            print("Stripped input is empty!\n", file=sys.stderr)
        return rewards, None
    
    ret_code, num_proofs_before, num_steps_before, _ = find_nr_of_proofs_and_steps_in_last_proof(
        filename, tokenizer, resp3, device, debug=debug
    )
    if ret_code != 0:
        if debug:
            print("Input filename is bad, function should not be called!\n", file=sys.stderr)
        return rewards, None
 
    with open(filename, "a") as f:
        f.write("\n" + text_generated)

    ret_code, num_proofs, num_steps, data_all = find_nr_of_proofs_and_steps_in_last_proof(
        filename, tokenizer, resp3, device, debug=debug
    )
    if ret_code != 0:
        if debug:
            if ret_code == -1:
                print(f"error_count > 0!\n", file=sys.stderr)
            else:
                print(f"Nr of proofs = 0!\n", file=sys.stderr)
        return rewards, None

    if num_proofs != num_proofs_before or num_steps != num_steps_before+1:
        if debug:
            if num_proofs != num_proofs_before:
                print(f"`num_proofs ({num_proofs}) != num_proofs_before ({num_proofs_before})` !\n", file=sys.stderr)
            else:
                print(f"`num_steps ({num_steps}) != num_steps_before+1 ({num_steps_before+1})` !\n", file=sys.stderr)
        return rewards, None

    # Id resp1:
    idxs = th.where(data_all == resp1)[0]
    if len(idxs) == 0:
        return rewards, None
    else:
        idx = idxs[-1].item()
        if debug:
            print("idx=", idx, file=sys.stderr)
            print("item at idx:", data_all[idx].item(), file=sys.stderr)
            print("data_all.shape=", data_all.shape, file=sys.stderr)
    if debug:
        print("Decoded:", [tokenizer.sp.id_to_piece(d) for d in data_all[idx:].cpu().tolist()], file=sys.stderr)
        # Example of the running above: ['<RESPONSE_1>', '▁', '<STATE_IN_PROGRESS>',...]
        # Tokenizer adds whitespace between special tokens. So state is encoded in 2 positions next. 
    if data_all.shape[0] <= idx+2:
        return rewards, None
    if data_all[idx+2].item() == st_progress:
        rewards[-1] = progress_rw
    elif data_all[idx+2].item() == st_subproof_complete:
        rewards[-1] = subproof_rw
    elif data_all[idx+2].item() == st_proof_complete and data_all[-1].item() == resp2:
        rewards[-1] = proof_rw
    elif data_all[idx+2].item() == st_proof_complete and data_all[-1].item() != resp2:
        rewards[-1] = proof_admitted_rw
    else:
        return rewards, None
    return rewards, data_all