import numpy as np
import torch as th
import utils.tokenization_utils.coq as coq
import utils.transformer_utils.transformer as transformer
import json
import torch as th
import pathlib
import copy
import os


def compute_gae(values, rewards, gamma=0.99, lam=0.95):
    """
    Generalized Advantage Estimation.
    We have no dones as in our case each part of data is only one step, one step has no dones except the last one.
    `rewards`: list<th.Tensor<double>>, tensor r_i has shape (1, R_i).
    `values`: same shape as rewards.
    `next_values`: list<double>, len(next_values) = len(values). next_values[i] is a next value after values[1,R_i-1]
    bootstrap value for the state after the last collected step).
    Returns `advantages` and `returns` of shape [(1,R_i) for i in range(len(rewards))], returns = advantages + values.
    """
    device = values.device
    N = rewards.shape[-1]
    advantage = th.zeros_like(rewards, dtype=th.float32, device=device)
    gae = 0.0
    for t in reversed(range(N)):
        delta = rewards[0,t] + gamma*values[0,t+1] - values[0,t]
        gae = delta + gamma * lam * gae
        advantage[0,t] = gae
    ret = advantage+values[:, :-1]
    return advantage, ret

def action_logprob(model, initial_state, actions):
    """
    - initial_state - contains initial internal coq state.
    - actions - sequence of generated steps.
    - model - If we assume it should have train, 
        then it should be done before calling a function
    """
    assert len(initial_state.shape) == 2
    assert len(actions.shape) == 2
    assert initial_state.shape[0] == actions.shape[0]
    assert actions.shape[1] > 0

    n = actions.shape[-1]
    input = th.cat([initial_state, actions[:,:-1]], dim=-1)
    logits = model(input)[:, -n:, :] # (B, n, V), n last out of sequence corresponding to next actions.
    log_probs = th.nn.functional.log_softmax(logits, dim=-1)
    action_log_probs = log_probs.gather(
        dim=-1,
        index=actions.unsqueeze(-1)
    ).squeeze(-1)  # (B, n)
    return action_log_probs

def value_function(model, initial_state, actions):
    """
    NOTE: we compute value starting before first action, and evaluating the last action.
    Thus we need 1 more value than number of actions.
    - initial_state - contains initial internal coq state
    - actions - sequence of generated steps
    - model - If we assume it should have train, 
        then it should be done before calling a function
    """
    assert len(initial_state.shape) == 2
    assert len(actions.shape) == 2
    assert initial_state.shape[0] == actions.shape[0]
    assert actions.shape[1] > 0

    n = actions.shape[-1]
    input = th.cat([initial_state, actions], dim=-1)
    logits = model(input, is_critic=True)[:, -n-1:, :] # (B, n+1, 1), (n+1) last out of sequence
    return logits.squeeze(-1) # (B, n+1)

def compute_entropy(model, initial_state, actions):
    # input: (B, Sx)
    # generated: (B, Sy)
    assert len(initial_state.shape) == 2
    assert len(actions.shape) == 2
    assert initial_state.shape[0] == actions.shape[0]
    assert actions.shape[1] > 0
    # m = initial_state.shape[1]
    n = actions.shape[-1]
    input = th.cat([initial_state, actions[:,:-1]], dim=-1) # (B, S), where S = m+(n-1)
    logits = model(input)[:, -n:, :] # (B, n, V) 
    log_probs = th.nn.functional.log_softmax(logits, dim=-1) # (B,n,V)
    probs = th.nn.functional.softmax(logits, dim=-1) # (B,n,V)
    entropy = (-probs*log_probs).sum(dim=-1) # (B,n)
    return entropy

def compute_clip_target(model, old_model, advantages, initial_state, actions, clip_eps):
    """
    We assume old_model already eval and detached.
    model has to be set to train.
    """
    assert len(initial_state.shape) == 2
    assert len(actions.shape) == 2
    assert initial_state.shape[0] == actions.shape[0]
    assert actions.shape[1] > 0
    # m = initial_state.shape[1]
    n = actions.shape[-1]
    with th.no_grad():
        log_old_probs = action_logprob(old_model, initial_state, actions)
    log_probs = action_logprob(model, initial_state, actions)
    ratio = th.exp(log_probs - log_old_probs)
    surr1 = ratio * advantages
    surr2 = th.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    return th.min(surr1, surr2).sum()

def ppo_single_value(content, model, old_model, tokenizer, cfg, device, epoch, iteration, step, logger):
    _, filename = coq.run_coq_contents(content, cfg.coq_filename)
    src = pathlib.Path(filename + ".json.tokndump")
    if not src.exists():
        print("No json.tokendump!!!")
        # We should skip
        return 0, 0, 0, 0, 1
    with open(src, "r") as file:
        file_contents = json.load(file)
    proof = file_contents["proofs"][-1]
    parsed = coq.parse_proof_json(proof)
    tokes = tokenizer.encode(parsed)
    data_all = th.tensor(np.concatenate(tokes), device=device)
    resp3 = coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=cfg.tokenizer.sentencepiece)
    data_divided, max_found = coq.divide_sequence(
        data_all,
        resp3,
        cfg.model.skip_size
    )
    seq = data_divided[-1].long().unsqueeze(0).to(device) # shape (B=0, S), with device=device?
    if seq.shape[1] > cfg.model.skip_size:
        return 0, 0, 0, 0, 2
    generated_topk = transformer.topk_generation(
        old_model, seq, cfg.rl.max_size, resp3, device, cfg.rl.nr_of_generated, cfg.rl.K
    ) # There are `cfg.rl.nr_of_generated` tensors of shape (-1,) (flattened, on `device`)
    N_ = []
    clip_target_sum_ = []
    critic_loss_sum_ = []
    entropy_sum_ = []
    for actions in generated_topk:
        generated = actions.detach().cpu().tolist() # list of tokens, one dimensional, 
        with open(f"{cfg.coq_filename}", "w") as file:
            file.write(content)
        rewards, seq2 = coq.find_reward(
            tokenizer,
            generated,
            cfg.coq_filename,
            cfg.tokenizer.sentencepiece, 
            device, 
            error_rw=cfg.rl.error_reward,
            progress_rw=cfg.rl.progress_reward,
            subproof_rw=cfg.rl.subproof_reward,
            proof_rw=cfg.rl.proof_reward,
            proof_admitted_rw=cfg.rl.proof_admitted_reward,
            debug=False
        )
        rewards = th.tensor(rewards, device=device).view(1,-1)
        # From `list<int> of len S` to tensor of shape (1, S)
        actions = actions.view(1,-1)
        assert rewards.shape == actions.shape, (
            f"Rewards shape {rewards.shape} != actions shape {actions.shape}"
        )
        # Up to this point: nothing interesting, advantages computed according to old model
        with th.no_grad():
            N = actions.shape[1]
            old_values = value_function(old_model, seq, actions)
            assert old_values.shape == (1, actions.shape[1] + 1)
            old_values[0, -1] = 0.0 # Last state is terminal, does value is 0.
            advantage, ret = compute_gae(old_values, rewards, cfg.rl.gamma, cfg.rl.lam)
        values = value_function(model, seq, actions)
        if N > 0:
            clip_target_sum = compute_clip_target(model, old_model, advantage, seq, actions, cfg.rl.clip_eps)
            critic_loss_sum = th.nn.functional.mse_loss(values[:,:-1], ret, reduction='sum')
            entropy_sum = compute_entropy(model, seq, actions).sum()
            cl_avg = clip_target_sum / N
            cr_avg = critic_loss_sum / N
            e_avg = entropy_sum / N
        else:
            clip_target_sum = 0.
            critic_loss_sum = 0.
            entropy_sum = 0.
            cl_avg = 0.
            cr_avg = 0.
            e_avg = 0.
        N_.append(N)
        clip_target_sum_.append(clip_target_sum)
        critic_loss_sum_.append(critic_loss_sum)
        entropy_sum_.append(entropy_sum)
        logger.log({
            "epoch": epoch,
            "iteration": iteration,
            "step": step,
            "reward": rewards[0,-1].item(),
            "generated_step_length": N,
            "clip": cl_avg,
            "critic": cr_avg,
            "entropy": e_avg,
            "loss_theoretical": cfg.rl.lr * (-cl_avg + cfg.rl.vf_coef * cr_avg - cfg.rl.ent_coef * e_avg)
        })
    return N_, clip_target_sum_, critic_loss_sum_, entropy_sum_, 0




def ppo_algorithm(model, optimizer, tokenizer, input_folder, cfg, device, logger, 
    until_update_old=2000, steps_batch=3, iterations=1, epochs=10):
    root = pathlib.Path(f"{input_folder}")
    model.train()

    for epoch in range(epochs):
        old_model = copy.deepcopy(model)
        old_model.requires_grad_(False)
        old_model.eval()
        counter_step_update_model = 0
        counter_step_update_old = 0
        loss = 0.
        optimizer.zero_grad()
        N = 0
        nr_of_steps = 0
        errors = 0
        skipped = 0
        for itr in range(iterations):
            for filename in root.rglob("*.v"):
                prefix = ""
                with open(filename, "r", encoding="utf-8") as file:
                    lines = file.readlines()
                idxFile = 0
                while idxFile < len(lines):
                    if "Proof." in lines[idxFile]:
                        prefix += lines[idxFile] # '\n' is already at the end
                        nr_of_steps += 1
                        # Analyze BEGIN
                        N_, cl_, cr_, entr_, ret_code = ppo_single_value(
                            prefix, model, old_model, tokenizer, 
                            cfg, device, epoch, itr, nr_of_steps, logger
                        )
                        if ret_code == 1:
                            errors += 1
                        elif ret_code == 2:
                            skipped += 1
                        else:
                            for i in range(len(N_)):
                                N += N_[i]
                                loss -= cl_[i]
                                loss += cfg.rl.vf_coef * cr_[i]
                                loss -= cfg.rl.ent_coef * entr_[i]
                                # No multiplication by lr because optimizer does that
                            counter_step_update_model += 1
                            counter_step_update_old += 1

                        if counter_step_update_model == steps_batch:
                            loss /= max(N, 1)
                            loss.backward()
                            th.nn.utils.clip_grad_norm_(
                                filter(lambda p: p.requires_grad, model.parameters()),
                                max_norm=cfg.rl.max_grad_norm
                            )
                            optimizer.step()
                            optimizer.zero_grad()
                            loss = 0.
                            counter_step_update_model = 0
                            N = 0
                        if counter_step_update_old == until_update_old:
                            old_model = copy.deepcopy(model)
                            old_model.requires_grad_(False)
                            old_model.eval()
                            counter_step_update_old = 0
                        # Analyze END
                        idxFile += 1

                        while idxFile < len(lines):
                            prefix += lines[idxFile] # '\n' is already at the end
                            if "Qed." in lines[idxFile] or "Defined." in lines[idxFile]:
                                break
                            nr_of_steps += 1
                            # Analyze BEGIN
                            N_, cl_, cr_, entr_, ret_code = ppo_single_value(
                                prefix, model, old_model, tokenizer, 
                                cfg, device, epoch, itr, nr_of_steps, logger
                            )
                            if ret_code == 1:
                                errors += 1
                            elif ret_code == 2:
                                skipped += 1
                            else:
                                for i in range(len(N_)):
                                    N += N_[i]
                                    loss -= cl_[i]
                                    loss += cfg.rl.vf_coef * cr_[i]
                                    loss -= cfg.rl.ent_coef * entr_[i]
                                counter_step_update_model += 1
                                counter_step_update_old += 1
                            if counter_step_update_model == steps_batch:
                                loss /= max(N, 1)
                                loss.backward()
                                th.nn.utils.clip_grad_norm_(
                                    filter(lambda p: p.requires_grad, model.parameters()),
                                    max_norm=cfg.rl.max_grad_norm
                                )
                                optimizer.step()
                                optimizer.zero_grad()
                                loss = 0.
                                counter_step_update_model = 0
                                N = 0
                            if counter_step_update_old == until_update_old:
                                old_model = copy.deepcopy(model)
                                old_model.requires_grad_(False)
                                old_model.eval()
                                counter_step_update_old = 0
                            # Analyze END
                            idxFile += 1
                    else:
                        prefix += lines[idxFile]
                    idxFile += 1
            if counter_step_update_model > 0:
                loss /= max(N, 1)
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    max_norm=cfg.rl.max_grad_norm
                )
                optimizer.step()
                optimizer.zero_grad()
                loss = 0.
                counter_step_update_model = 0
                N = 0
            if counter_step_update_old > until_update_old:
                old_model = copy.deepcopy(model)
                old_model.requires_grad_(False)
                old_model.eval()
                counter_step_update_old = 0
        print("errors:", errors)
        print("skipped:", skipped)
        print("nr_of_steps:", nr_of_steps)
    
        os.makedirs(os.path.dirname(cfg.model.path), exist_ok=True)
        if epoch % cfg.model_save_freq == 0:
            th.save(model.state_dict(), f"{cfg.model.path}_{epoch:03d}.npz")
        th.save(model.state_dict(), f"{cfg.model.path}.npz")

#################################################################################

def make_frozen_copy(model):
    old_model = copy.deepcopy(model)
    old_model.requires_grad_(False)
    old_model.eval()
    return old_model

def update_loss(loss, N, N_, cl_, cr_, entr_, cfg):
    for i in range(len(N_)):
        N += N_[i]
        loss -= cl_[i]
        loss += cfg.rl.vf_coef * cr_[i]
        loss -= cfg.rl.ent_coef * entr_[i]
        # No multiplication by lr because optimizer does that
    return N, loss

def update_model(model, optimizer, loss, N, cfg):
    loss /= max(N, 1)
    loss.backward()
    th.nn.utils.clip_grad_norm_(
        filter(lambda p: p.requires_grad, model.parameters()),
        max_norm=cfg.rl.max_grad_norm
    )
    optimizer.step()
    optimizer.zero_grad()
    loss = 0.
    N = 0
    return model, optimizer, N, loss

def update_model_divided(actor, critic, optimizer_actor, optimizer_critic, loss, N, cfg):
    loss /= max(N, 1)
    loss.backward()
    th.nn.utils.clip_grad_norm_(
        filter(lambda p: p.requires_grad, actor.parameters()),
        max_norm=cfg.rl.max_grad_norm
    )
    th.nn.utils.clip_grad_norm_(
        filter(lambda p: p.requires_grad, critic.parameters()),
        max_norm=cfg.rl.max_grad_norm
    )
    optimizer_actor.step()
    optimizer_critic.step()
    optimizer_actor.zero_grad()
    optimizer_critic.zero_grad()
    loss = 0.
    N = 0
    return actor, critic, optimizer_actor, optimizer_critic, N, loss

def ppo_single_value_divided(content, actor, critic, old_actor, old_critic, tokenizer, cfg, device, epoch, iteration, step, logger):
    _, filename = coq.run_coq_contents(content, cfg.coq_filename)
    src = pathlib.Path(filename + ".json.tokndump")
    if not src.exists():
        print("No json.tokendump!!!")
        # We should skip
        return 0, 0, 0, 0, 1
    with open(src, "r") as file:
        file_contents = json.load(file)
    proof = file_contents["proofs"][-1]
    parsed = coq.parse_proof_json(proof)
    tokes = tokenizer.encode(parsed)
    data_all = th.tensor(np.concatenate(tokes), device=device)
    resp3 = coq.find_token_nr(tokenizer, "TOKEN_RESPONSE_3", sentencepiece=cfg.tokenizer.sentencepiece)
    data_divided, max_found = coq.divide_sequence(
        data_all,
        resp3,
        cfg.model.skip_size
    )
    seq = data_divided[-1].long().unsqueeze(0).to(device) # shape (B=0, S), with device=device?
    if seq.shape[1] > cfg.model.skip_size:
        return 0, 0, 0, 0, 2
    generated_topk = transformer.topk_generation(
        old_actor, seq, cfg.rl.max_size, resp3, device, cfg.rl.nr_of_generated, cfg.rl.K
    ) # There are `cfg.rl.nr_of_generated` tensors of shape (-1,) (flattened, on `device`)
    N_ = []
    clip_target_sum_ = []
    critic_loss_sum_ = []
    entropy_sum_ = []
    for actions in generated_topk:
        generated = actions.detach().cpu().tolist() # list of tokens, one dimensional, 
        # last one should be probably <RESPONSE_3>
        with open(f"{cfg.coq_filename}", "w") as file:
            file.write(content)
        rewards, seq2 = coq.find_reward(
            tokenizer,
            generated,
            cfg.coq_filename,
            cfg.tokenizer.sentencepiece, 
            device, 
            error_rw=cfg.rl.error_reward,
            progress_rw=cfg.rl.progress_reward,
            subproof_rw=cfg.rl.subproof_reward,
            proof_rw=cfg.rl.proof_reward
        )
        rewards = th.tensor(rewards, device=device).view(1,-1)
        # From `list<int> of len S` to tensor of shape (1, S)
        actions = actions.view(1,-1)
        # Up to this point: nothing interesting, advantages computed according to old model
        with th.no_grad():
            N = actions.shape[1]
            old_values = value_function(old_critic, seq, actions)
            old_values[0, -1] = 0.0 # Last state is terminal, does value is 0.
            advantage, ret = compute_gae(old_values, rewards, cfg.rl.gamma, cfg.rl.lam)
        values = value_function(critic, seq, actions)
        if N > 0:
            clip_target_sum = compute_clip_target(actor, old_actor, advantage, seq, actions, cfg.rl.clip_eps)
            critic_loss_sum = th.nn.functional.mse_loss(values[:,:-1], ret, reduction='sum')
            entropy_sum = compute_entropy(actor, seq, actions).sum()
            cl_avg = clip_target_sum / N
            cr_avg = critic_loss_sum / N
            e_avg = entropy_sum / N
        else:
            clip_target_sum = 0.
            critic_loss_sum = 0.
            entropy_sum = 0.
            cl_avg = 0.
            cr_avg = 0.
            e_avg = 0.
        N_.append(N)
        clip_target_sum_.append(clip_target_sum)
        critic_loss_sum_.append(critic_loss_sum)
        entropy_sum_.append(entropy_sum)
        logger.log({
            "epoch": epoch,
            "iteration": iteration,
            "step": step,
            "reward": rewards[0,-1].item(),
            "generated_step_length": N,
            "clip": cl_avg,
            "critic": cr_avg,
            "entropy": e_avg,
            "loss_theoretical": cfg.rl.lr * (-cl_avg + cfg.rl.vf_coef * cr_avg - cfg.rl.ent_coef * e_avg)
        })
    return N_, clip_target_sum_, critic_loss_sum_, entropy_sum_, 0

def ppo_algorithm_divided(actor, critic, optimizer_actor, optimizer_critic, tokenizer, input_folder, cfg, device, logger, 
    until_update_old=2000, steps_batch=3, iterations=1, epochs=10):
    root = pathlib.Path(f"{input_folder}")
    actor.train()
    critic.train()

    for epoch in range(epochs):
        old_actor = make_frozen_copy(actor)
        old_critic = make_frozen_copy(critic)

        counter_step_update_model = 0
        counter_step_update_old = 0
        loss = 0.
        optimizer_actor.zero_grad()
        optimizer_critic.zero_grad()
        N = 0
        nr_of_steps = 0
        errors = 0
        skipped = 0
        for itr in range(iterations):
            for filename in root.rglob("*.v"):
                prefix = ""
                with open(filename, "r", encoding="utf-8") as file:
                    lines = file.readlines()
                idxFile = 0
                while idxFile < len(lines):
                    if "Proof." in lines[idxFile]:
                        prefix += lines[idxFile] # '\n' is already at the end
                        nr_of_steps += 1
                        # Analyze BEGIN
                        N_, cl_, cr_, entr_, ret_code = ppo_single_value_divided(
                            prefix, actor, critic, old_actor, old_critic, tokenizer, 
                            cfg, device, epoch, itr, nr_of_steps, logger
                        )
                        if ret_code == 1:
                            errors += 1
                        elif ret_code == 2:
                            skipped += 1
                        else:
                            N, loss = update_loss(loss, N, N_, cl_, cr_, entr_, cfg)
                            counter_step_update_model += 1
                            counter_step_update_old += 1

                        if counter_step_update_model == steps_batch:
                            actor, critic, optimizer_actor, optimizer_critic, N, loss = update_model_divided(
                                actor, critic, optimizer_actor, optimizer_critic,
                                loss, N, cfg
                            )
                            counter_step_update_model = 0
                        if counter_step_update_old == until_update_old:
                            old_actor = make_frozen_copy(actor)
                            old_critic = make_frozen_copy(critic)
                            counter_step_update_old = 0
                        # Analyze END
                        idxFile += 1

                        while idxFile < len(lines):
                            prefix += lines[idxFile] # '\n' is already at the end
                            if "Qed." in lines[idxFile] or "Defined." in lines[idxFile]:
                                break
                            nr_of_steps += 1
                            # Analyze BEGIN
                            N_, cl_, cr_, entr_, ret_code = ppo_single_value_divided(
                                prefix, actor, critic, old_actor, old_critic, tokenizer, 
                                cfg, device, epoch, itr, nr_of_steps, logger
                            )
                            if ret_code == 1:
                                errors += 1
                            elif ret_code == 2:
                                skipped += 1
                            else:
                                N, loss = update_loss(loss, N, N_, cl_, cr_, entr_, cfg)
                                counter_step_update_model += 1
                                counter_step_update_old += 1
                            if counter_step_update_model == steps_batch:
                                actor, critic, optimizer_actor, optimizer_critic, N, loss = update_model_divided(
                                    actor, critic, optimizer_actor, optimizer_critic,
                                    loss, N, cfg
                                )
                                counter_step_update_model = 0
                            if counter_step_update_old == until_update_old:
                                old_actor = make_frozen_copy(actor)
                                old_critic = make_frozen_copy(critic)
                                counter_step_update_old = 0
                            # Analyze END
                            idxFile += 1
                    else:
                        prefix += lines[idxFile]
                    idxFile += 1
            if counter_step_update_model > 0:
                actor, critic, optimizer_actor, optimizer_critic, N, loss = update_model_divided(
                    actor, critic, optimizer_actor, optimizer_critic,
                    loss, N, cfg
                )
                counter_step_update_model = 0
            if counter_step_update_old > until_update_old:
                old_actor = make_frozen_copy(actor)
                old_critic = make_frozen_copy(critic)
                counter_step_update_old = 0
        print("errors:", errors)
        print("skipped:", skipped)
        print("nr_of_steps:", nr_of_steps)
    
        os.makedirs(os.path.dirname(cfg.model.path), exist_ok=True)
        if epoch % cfg.model_save_freq == 0:
            th.save(actor.state_dict(), f"{cfg.model.path}_actor_{epoch:03d}.npz")
            th.save(critic.state_dict(), f"{cfg.model.path}_critic_{epoch:03d}.npz")
        th.save(actor.state_dict(), f"{cfg.model.path}_actor.npz")
        th.save(critic.state_dict(), f"{cfg.model.path}_critic.npz")
