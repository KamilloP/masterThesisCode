from utils.transformer_utils import transformer
from utils.tokenization_utils import coq
from utils.ppo_utils import ppo2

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
            config_name="fine_tuning2")
def main(cfg: DictConfig):
    assert cfg.model.head_dim * cfg.model.num_heads == cfg.model.hidden_dim, "head_dim*num_heads != hidden_dim!"
    assert cfg.model.num_heads % cfg.model.num_kv_heads == 0, "num_heads % num_kv_heads != 0!"
    assert cfg.steps_batch_old > 0
    assert cfg.steps_batch > 0
    assert cfg.steps_batch_old % cfg.steps_batch == 0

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

        if not cfg.use_shared:
            # Freezing whole model
            for param in model.parameters():
                param.requires_grad = False

            # Ublock actor and critic
            for param in model.actor.parameters():
                param.requires_grad = True

            for param in model.critic.parameters():
                param.requires_grad = True

        optimizer = th.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.rl.lr
        )
        model.train()

        ppo2.ppo_algorithm(
            model, optimizer, tokenizer, cfg.input_folder, cfg, device, logger, 
            until_update_old=cfg.steps_batch_old, steps_batch=cfg.steps_batch, iterations=cfg.iterations, 
            epochs=cfg.num_epochs
        )


if __name__ == '__main__':
    sys.exit(main())

