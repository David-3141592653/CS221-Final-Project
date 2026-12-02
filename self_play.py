import numpy as np
import time

from mcts import *
from environment import *
from buffer import *

def self_play(env, mcts, replay_buffer):
    state = env.reset()
    done = False
    game_history = []

    move_idx = 0

    while not done:

        # get policy

        start_time = time.perf_counter() 
        
        pi, max_depth, avg_depth = mcts.search(env)
        temp = get_temperature(move_idx)
        action = pick_action(env, pi, temp)]

        end_time = time.perf_counter()
        search_time = end_time - start_time # just for complexity calculations
        
        game_history.append((state.copy(), pi.copy(), env.current_player, env.legal_mask_array(), search_time, max_depth, avg_depth))
        state, done = env.step(action)

        move_idx += 1

    # now, update rewards based on who won
    winner = env.winner()

    for state, pi, player, legal_mask, search_time, max_depth, avg_depth in game_history:

        # reward 0 for draw, 1 if you are the winner, -1 if you are the loser -
        # little trick here is just multiply
        reward = winner * player

        replay_buffer.push(state, pi, reward, legal_mask, search_time, max_depth, avg_depth)

    return winner

# helper method to get temperature (TODO: MESS AROUND WITH THIS)
def get_temperature(move_idx):
    # classic AlphaZero-style schedule
    if move_idx < 10:
        return 1.0
    else:
        return 0.1

# helper method to get action from policy
def pick_action(env, pi, temp):
    pi = np.array(pi)

    masked = env.legal_mask(pi)

    if temp == 0:
        return np.argmax(masked)

    if temp != 1:
        masked = np.exp(np.log(masked + 1e-8) / temp) # TWEAK +1e-8?

    masked /= np.sum(masked)
    return np.random.choice(np.arange(7), p=masked)
