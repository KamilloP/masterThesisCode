from utils.tokenization_utils import coq
from utils.tokenization_utils.coq import trim_text, run_coq_contents, create_tokenizer, parse_proof_json
import torch as th
import pathlib

import hydra
from omegaconf import DictConfig, OmegaConf

import wandb
from contextlib import nullcontext

def _test_template(cfg: DictConfig, state_file: str, tmp_file: str, command: str, expected_rw: float):
    state_dir = "tests/data/reward/"
    tmp_dir = "tests/tmp/reward/"
    state_file = state_dir + state_file
    tmp_file = tmp_dir + tmp_file
    pathlib.Path(state_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(tmp_dir).mkdir(parents=True, exist_ok=True)

    if cfg.tokenizer.sentencepiece:
        tokenizer = create_tokenizer(src=cfg.tokenizer.prefix+".model", sentencepiece_tokenizer=True)    
    else:
        tokenizer = create_tokenizer(src=cfg.tokenizer.src, sentencepiece_tokenizer=False)
    device = th.device(cfg.model.device)

    resp3 = coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=cfg.tokenizer.sentencepiece)
    with open(state_file, "r") as f:
        contents = f.read()
    with open(tmp_file, "w+") as f:
        f.write(contents)
    generated = command
    generated = tokenizer.encode(generated)
    generated.append(resp3)
    rewards, seq = coq.find_reward(
        tokenizer,
        generated,
        tmp_file,
        cfg.tokenizer.sentencepiece, 
        device, 
        error_rw=cfg.rl.error_reward,
        progress_rw=cfg.rl.progress_reward,
        subproof_rw=cfg.rl.subproof_reward,
        proof_rw=cfg.rl.proof_reward,
        proof_admitted_rw=cfg.rl.proof_admitted_reward,
        debug=True
    )
    assert len(rewards.shape) == 1
    assert rewards.shape[0] == len(generated)
    assert (rewards[:-1] != 0).sum() == 0 
    # if rewards[-1] != expected_rw and seq is not None:
    #     print(tokenizer.decode(seq.cpu().tolist()))
    assert rewards[-1] == expected_rw, f"reward wrong: expected={expected_rw}, got={rewards[-1]}"

def test_last_token_not_response3():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("-3 - state in progress, but last token not <RESPONSE_3>. Expected error reward.")
    state_dir = "tests/data/reward/"
    tmp_dir = "tests/tmp/reward/"
    state_file = state_dir + "cantor_input_3.v"
    tmp_file = tmp_dir + "_3_no_response_3.v"
    pathlib.Path(state_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(tmp_dir).mkdir(parents=True, exist_ok=True)

    if cfg.tokenizer.sentencepiece:
        tokenizer = create_tokenizer(src=cfg.tokenizer.prefix+".model", sentencepiece_tokenizer=True)    
    else:
        tokenizer = create_tokenizer(src=cfg.tokenizer.src, sentencepiece_tokenizer=False)
    device = th.device(cfg.model.device)

    resp3 = coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=cfg.tokenizer.sentencepiece)
    with open(state_file, "r") as f:
        contents = f.read()
    with open(tmp_file, "w+") as f:
        f.write(contents)
    generated = "rewrite <-(Nat.add_1_r (y + _)), <-(Nat.add_1_r x)."
    generated = tokenizer.encode(generated)
    # No <RESPONSE_3> at the end!
    rewards, seq = coq.find_reward(
        tokenizer,
        generated,
        tmp_file,
        cfg.tokenizer.sentencepiece, 
        device, 
        error_rw=cfg.rl.error_reward,
        progress_rw=cfg.rl.progress_reward,
        subproof_rw=cfg.rl.subproof_reward,
        proof_rw=cfg.rl.proof_reward,
        proof_admitted_rw=cfg.rl.proof_admitted_reward,
        debug=True
    )
    assert len(rewards.shape) == 1
    assert rewards.shape[0] == len(generated)
    assert (rewards[:-1] != 0).sum() == 0 
    # if rewards[-1] != expected_rw and seq is not None:
    #     print(tokenizer.decode(seq.cpu().tolist()))
    assert rewards[-1] == cfg.rl.error_reward, f"reward wrong: expected={cfg.rl.error_reward}, got={rewards[-1]}"


def test_progress():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("-3 - state in progress, no error. Expected progress reward.")
    _test_template(cfg,
        "cantor_input_3.v", 
        "_3.v", 
        "rewrite <-(Nat.add_1_r (y + _)), <-(Nat.add_1_r x).", 
        cfg.rl.progress_reward
    )

def test_last_not_qed():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("-2, generated actions end proof. Only 'Qed.' remaining. Expected proof reward.")
    _test_template(cfg, 
        "cantor_input_2.v", 
        "_2.v", 
        "now rewrite Nat.add_assoc, <-Nat.add_assoc; apply Nat.le_add_l.", 
        cfg.rl.proof_reward
    )

def test_qed():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("-1 - all proved,'Qed.' as new actions. Expected proof_reward.")
    _test_template(cfg, 
        "cantor_input_1.v", 
        "_1.v", 
       "Qed.", 
        cfg.rl.proof_admitted_reward
    )

def test_bad_qed():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("-1 - all proved,'QedBad.' as new action. Expected error_reward.")
    _test_template(cfg, 
        "cantor_input_1.v", 
        "_1_bad.v", 
       "QedBad.", 
        cfg.rl.error_reward
    )

def test_pnat_qed():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -1 - all proved,'Qed.' as new actions. Expected proof_admitted_reward.")
    _test_template(cfg, 
        "Pnat_1.v", 
        "_1_pnat.v", 
       "Qed.", 
        cfg.rl.proof_admitted_reward
    )

def test_pnat_last_not_qed():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -2, generated actions end proof. Only 'Qed.' remaining. Expected proof reward.")
    _test_template(cfg, 
        "Pnat_2.v", 
        "_2_pnat.v", 
        "now rewrite add_succ_l, !inj_succ, IHp.", 
        cfg.rl.proof_reward
    )

def test_pnat_progress():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -6 - state in progress, no error. Expected progress reward.")
    _test_template(cfg,
        "Pnat_6.v", 
        "_6_pnat.v", 
        "induction p as [|p IHp] using peano_ind; intros q.", 
        cfg.rl.progress_reward
    )

def test_pnat_subproof():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -4 - subproof, no error. Expected subproof reward.")
    _test_template(cfg,
        "Pnat_4.v", 
        "_4_pnat.v", 
        "now rewrite add_1_l, inj_succ.", 
        cfg.rl.subproof_reward
    )

def test_pnat_begin_subproof():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -3 - begin subproof, no error. Expected progress reward.")
    _test_template(cfg,
        "Pnat_3.v", 
        "_3_pnat.v", 
        "-", 
        cfg.rl.progress_reward
    )

def test_pnat_whitespaces():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -6 - state in progress, whitespaces only. Expected error reward.")
    _test_template(cfg,
        "Pnat_6.v", 
        "_6_pnat_whitespaces.v", 
        "    ", 
        cfg.rl.error_reward
    )

def test_pnat_comment():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -6 - state in progress, comment only. Expected error reward.")
    _test_template(cfg,
        "Pnat_6.v", 
        "_6_pnat_comment.v", 
        "(* Hello *)", 
        cfg.rl.error_reward
    )

def test_pnat_too_many_steps():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -6 - state in progress, two steps. Expected error reward.")
    _test_template(cfg,
        "Pnat_6.v", 
        "_6_pnat_two_steps.v", 
        "induction p as [|p IHp] using peano_ind; intros q. -", 
        cfg.rl.error_reward
    )

def test_pnat_too_many_proofs():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("Pnat: -6 - state in progress, generated sequence prove theory and starts another. Expected error reward.")
    _test_template(cfg,
        "Pnat_6.v", 
        "_6_pnat_many_proofs.v",
        "induction p as [|p IHp] using peano_ind; intros q.\n" +
        "- \n now rewrite add_1_l, inj_succ. \n" +
        "- now rewrite add_succ_l, !inj_succ, IHp. \n" +
        "Qed.\n\n " +
        "Theorem inj_mul p q : to_nat (p * q) = to_nat p * to_nat q. \n" +
        "Proof.\n" +
        "revert q.\n" +
        "induction p as [|p IHp] using peano_ind; simpl; intros; trivial.",
        cfg.rl.error_reward
    )

# def test_after_qed():
#     with hydra.initialize(version_base=None, config_path="../conf"):
#         cfg: DictConfig = hydra.compose(config_name="config")
#     print("0 - added step after last proof. Expected error.")
#     _test_template(cfg, 
#         "cantor_input_0.v", 
#         "_0.v", 
#        "now rewrite Nat.add_assoc, <-Nat.add_assoc; apply Nat.le_add_l.", 
#         cfg.rl.error_reward
#     )

def test_state_in_progress_with_bad_generated():
    with hydra.initialize(version_base=None, config_path="../conf"):
        cfg: DictConfig = hydra.compose(config_name="config")
    print("-3 - state in progress, but error in generated sequence. Expected error reward.")
    _test_template(cfg, 
        "cantor_input_3.v", 
        "_3_error.v", 
       "rewrite <-(Nat.add_1_r (y + _)), <-(Nat.add_1_r x)({}).",
        cfg.rl.error_reward
    )

# TODO: test subproof
