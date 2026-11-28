import torch

from nets import *
from environment import *
from mcts import *
from buffer import *
from save_and_load import *
from self_play import *
from train import *

"""
# ==================================================
# WHAT I RUN TO INITIATE TRAINING
# ==================================================

env = Connect4Env()
net = AlphaNet().to(device)
mcts = MCTS(net, env, c_puct=1.5, sims=100)
optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
buffer = ReplayBuffer()

#training_loop_integration_test(net, env, optimizer, mcts, buffer)
"""

"""
# ==================================================
# WHAT I RUN TO RESUME TRAINING
# ==================================================
def resume_training(net_filepath):
    env = Connect4Env()
    net = AlphaNet().to(device)
    mcts = MCTS(net, env, sims=200)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    buffer = ReplayBuffer()

    start_epoch = load_net(net, optimizer, net_filepath)

    training_loop_integration_test(net, env, optimizer, mcts, buffer, start_epoch)

resume_training("/content/drive/MyDrive/AlphaConnects/AlphaConnect_epoch_500.pt")
"""
