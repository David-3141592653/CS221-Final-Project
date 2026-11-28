"""
This baseline will play a random legal move, unless there is a winning move for it,
or the opponent.

That is, it will play a win if one exists, and otherwise a block if one exists
"""

import numpy as np

from environment import *
from oracle_evaluation import pick_action

def winning_move(env): # returns none if none exists
    pass

def blocking_move(env): # returns none if none exists
    pass

def clever_baseline_action(env):
    w = winning_move(env)
    if w:
        return w

    b = blocking_move(env)
    if b:
        return b

    pi = np.array([1/7,1/7,1/7,1/7,1/7,1/7,1/7])
    return pick_action(env, pi, 1)
