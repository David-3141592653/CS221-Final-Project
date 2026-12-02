import torch
import torch.nn as nn
import torch.nn.functional as F

from nets import *
from environment import *
from buffer import *
from mcts import *
from self_play import *

from save_and_load import *

def learn_from_game_batch(net, env, optimizer, buffer, batch_size, policy_to_value_loss_ratio=1, debug=False):

    # get training sample
    states, pis, rewards, legal_masks, _ = buffer.sample(batch_size)

    if 1 == 0: #debug:
        print("Batch stats:")
        print("states:", states.shape)
        print("pis mean:", np.mean(pis))
        print("rewards mean:", np.mean(rewards))

    # convert to torch tensors
    states = torch.tensor(states, dtype=torch.float32).to(device)
    pis = torch.tensor(pis, dtype=torch.float32).to(device)
    rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(device)
    legal_masks = torch.tensor(legal_masks).to(device)

    if 1 == 0: #debug:
        print("illegal pi mass:", (pis * (1 - legal_masks)).sum(dim=1)[:5])

    # predictions
    pred_policy, pred_value = net(states)

    if 1 == 0: #debug:
        print("\nPOLICY MASKING CHECK")

        print("mask sum per sample (first 5):",
              legal_masks.sum(dim=1)[:5].detach().cpu().numpy())

        print("pred_policy min/max:",
              pred_policy.min().item(),
              pred_policy.max().item())

        print("any NaNs in logits:",
              torch.isnan(pred_policy).any().item())

        print("pis sum:", pis.sum(dim=1)[:5])
        print("masked legal sum:", legal_masks.sum(dim=1)[:5])
        print("pis max per sample:", pis.max(dim=1)[0][:5])

    if 1 == 0: #debug:
        print("pred_policy mean/std:",
            pred_policy.mean().item(),
            pred_policy.std().item())
        print("pred_value mean:",
            pred_value.mean().item())

    # loss
    log_probs = F.log_softmax(pred_policy, dim=1)
    policy_loss = -(pis * log_probs).sum(dim=1).mean()
    value_loss = F.mse_loss(pred_value, rewards)

    n = policy_to_value_loss_ratio
    loss = policy_loss * (n / (n+1)) + value_loss * (1/(n+1))

    if 1 == 0: #debug:
        print("policy loss:", policy_loss.item())
        print("value loss:", value_loss.item())
        print("total loss:", loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if 1 == 0: #debug:
        total_norm = sum(p.data.norm().item() for p in net.parameters())
        print("weight norm:", total_norm)

    return loss

def train(net, env, optimizer, mcts, buffer, batch_size=100, start_epoch=0, epochs=1000, self_plays_per_epoch=100, batch_trains_per_epoch=100, debug=False):
    # update sims number based on training resuming
    for e in range(start_epoch // 100 + 1):
        mcts.sims += min(max(700-mcts.sims, 0), int(100 / (e+100) * 100))

    for e in range(start_epoch, epochs + start_epoch):
        print("epoch:", e+1)

        # play
        for p in range(self_plays_per_epoch):
            self_play(env, mcts, buffer)

        #print("buffer length:", len(buffer))

        # make sure we get a sizeable buffer before training begins
        if len(buffer) < batch_size:
            continue

        # training step
        for t in range(batch_trains_per_epoch):
            learn_from_game_batch(net, env, optimizer, buffer, batch_size, debug=debug)

        # printouts
        if e % 10 == 0:
            print("epoch, len(buffer):", e+1, len(buffer))
            if debug:
                pass #learning_check(net, mcts, env)
            if e % 10 == 0:
                save_net(net, optimizer, e)
                if e % 100 == 0:
                    mcts.sims += min(max(700-mcts.sims, 0), int(100 / (e+100) * 100))

                    print("updated sims:", mcts.sims)
