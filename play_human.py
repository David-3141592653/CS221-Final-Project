import numpy as np
import torch

from nets import *
from environment import *
from buffer import *
from mcts import *
from save_and_load import *

def play_vs_ai(net, mcts, env, human_first=True, eval=False):
    state = env.reset()
    done = False

    print("You are X (1) and AI is O (-1)" if human_first else
          "AI is X (1) and you are O (-1)")

    while not done:
        env.render()

        if env.current_player == (1 if human_first else -1):
            # HUMAN TURN
            legal = env.legal_actions()
            print("Legal moves:", legal)

            move = int(input("Your move (0-6): "))

            if move not in legal:
                print("Illegal move, try again.")
                continue

        else:
            # AI TURN (MCTS)
            pi, _, _ = mcts.search(env)

            move = int(np.argmax(env.legal_mask(pi)))
            print(f"AlphaConnect plays: {move}")

        state, done = env.step(move)

    env.render()

    winner = env.winner()

    if winner == 1:
        print("Player 1 wins")
    elif winner == -1:
        print("Player -1 wins")
    else:
        print("Draw")
      
"""
net = AlphaNet().to(device)
checkpoint = torch.load("/content/drive/MyDrive/AlphaConnects/AlphaConnect_epoch_470.pt", map_location=device)

net.load_state_dict(checkpoint["state_dict"])

env = Connect4Env()
mcts = MCTS(net, env, sims=1000, eval=True)

play_vs_ai(net, mcts, env, human_first=False)
"""
