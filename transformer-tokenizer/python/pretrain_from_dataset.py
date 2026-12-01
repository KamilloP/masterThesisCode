from utils.transformer_utils import transformer
from utils.tokenization_utils import coq

import torch as th
import pathlib
import sys
import os

import hydra
from omegaconf import DictConfig, OmegaConf

import wandb
from contextlib import nullcontext

class Logger:
    def __init__(self, run):
        self.run = run

    def log(self, data):
        if self.run is not None:
            self.run.log(data)
        else:
            print(data)

@hydra.main(version_base=None,
            config_path="conf",
            config_name="pretrain")
def main(cfg: DictConfig):
    assert cfg.model.head_dim * cfg.model.num_heads == cfg.model.hidden_dim, "head_dim*num_heads != hidden_dim!"
    assert cfg.model.num_heads % cfg.model.num_kv_heads == 0, "num_heads % num_kv_heads != 0!"
    assert cfg.lr > 0, "lr <=0!"
    assert cfg.damping_factor >= 0 and cfg.damping_factor <= 1

    th.manual_seed(cfg.seed)

    if cfg.wandb.enabled:
        ctx = wandb.init(
            project=cfg.wandb.project,
            config=OmegaConf.to_container(
                cfg,
                resolve=True
            ),
        )
    else:
        ctx = nullcontext(None)
    with ctx as run:
        logger = Logger(run)
        if cfg.tokenizer.sentencepiece:
            if cfg.tokenizer.spm_create_dataset:
                coq.create_joint_json_data(cfg.input_folder, cfg.tokenizer.src, tmp_file=cfg.coq_filename)
            if cfg.tokenizer.spm_train_from_dataset:
                coq.train_sentencepiece_tokenizer(cfg.tokenizer.src, vocab_size=cfg.tokenizer.spm_size, model_prefix=cfg.tokenizer.prefix)
            tokenizer = coq.create_tokenizer(src=cfg.tokenizer.prefix+".model", sentencepiece_tokenizer=True)    
            # coq.SPTokenizer("tokenizers/coq_sp.model")
            vocab_size = tokenizer.vocab_size()
        else:
            tokenizer = coq.create_tokenizer(src=cfg.tokenizer.src, sentencepiece_tokenizer=False)
            vocab_size = len(tokenizer) # Note, that special tokens have been added. As a result we cannot use tokenizer.vocab_size.
        device = th.device(cfg.model.device)
        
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
            window_size=cfg.model.window_size,
            use_flash_attention=cfg.model.use_flash_attention,
            use_activation_checkpointing=cfg.model.use_activation_checkpointing
        ).to(device)
        if cfg.load_model:
            model.load_state_dict(th.load(f"{cfg.model.path}.npz", map_location=device))
        num_params = sum(p.numel() for p in model.parameters())
        print("Nr of model parameters:", num_params)
        optimizer = th.optim.AdamW(model.parameters(), lr=cfg.lr)
        

        root = pathlib.Path(f"{cfg.input_folder}")
        for i in range(cfg.num_epochs):
            model.train()
            total_loss = 0.
            total_nr_of_proofs = 0.
            max_seq_len = 0
            skipped = 0
            for file in root.rglob("*.npz"):
                sample = th.load(file)
                data_all = sample["tokens"].to(device)
                data_divided, max_found = coq.divide_sequence(
                    data_all,
                    coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=cfg.tokenizer.sentencepiece), 
                    cfg.model.skip_size
                )
                print("Max found:", max_found)
                for data in data_divided:
                    data = data.long().unsqueeze(0).to(device) # Shape: (1, seq_len)
                    mask = coq.compute_mask(tokenizer, data, device, sentencepiece=cfg.tokenizer.sentencepiece) # From TOKEN_RESPONSE_2 to TOKEN_RESPONSE_3. 
                    # Note, that mask has dtype=float type and shape (1,seq)
                    mask = mask[:, 1:]
                    sum_ = mask.sum()
                    print(f"Mask sum: {sum_}, out of {mask.shape[1]}")
                    if sum_ > 0:
                        mask /= sum_
                        mask *= cfg.damping_factor
                        mask += (1.-cfg.damping_factor) / mask.shape[1]
                    else:
                        mask = th.ones_like(mask) / mask.shape[1]
                    max_seq_len = max(max_seq_len, data.shape[1])
                    print("Whole sequence shape:", data.shape)
                    if data.shape[1] <= cfg.model.skip_size:
                        total_nr_of_proofs += 1.
                        total_loss += transformer.train_step(model, optimizer, data[:, :-1], data[:, 1:], weights=mask.to(device), device=device)
                    else:
                        skipped += 1
            
            logger.log({
                "epoch": i,
                "nr_of_proofs": total_nr_of_proofs,
                "train_loss": total_loss/max(total_nr_of_proofs, 1),
                "nr_of_skipped": skipped,
                "max_seq_len": max_seq_len
            })
            if not cfg.wandb.enabled:
                with open(cfg.wandb.log_file, "a") as file:
                    file.write(f"train {i}: {total_loss/total_nr_of_proofs}\n")
        
            os.makedirs(os.path.dirname(cfg.model.path), exist_ok=True)
            if i % cfg.model_save_freq == 0:
                th.save(model.state_dict(), f"{cfg.model.path}_{i:03d}.npz")
            th.save(model.state_dict(), f"{cfg.model.path}.npz")


if __name__ == '__main__':
    sys.exit(main())

