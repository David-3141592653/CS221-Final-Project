"""
This baseline will play a random legal move, unless there is a winning move for it,
or the opponent.

That is, it will play a win if one exists, and otherwise a block if one exists
"""

import numpy as np

from environment import *
from self_play import pick_action

def winning_move(env):  
    """
    For each action, check what happens if you move there - if 
    check_win returns, that's the move

    Manually messing with the board to look ahead, and then undoing the move,
    is most efficient here.
    """
    
    player = env.current_player

    for action in env.legal_actions():
        for r in reversed(range(env.ROWS)):
            if env.board[r, action] == 0:
                env.board[r, action] = player
                break

        if env.check_win(player):
            env.board[r, action] = 0
            return action

        env.board[r, action] = 0

    return None

def blocking_move(env):
    """
    Same idea; for every move opponent can play if we pass our move,
    if any of them win, we play there first.

    Again messing with the board manually is most efficient here.
    """
    
    opponent = -env.current_player

    for action in env.legal_actions():
        for r in reversed(range(env.ROWS)):
            if env.board[r, action] == 0:
                env.board[r, action] = opponent
                break

        if env.check_win(opponent):
            env.board[r, action] = 0
            return action

        env.board[r, action] = 0

    return None

def clever_baseline_action(env):
    w = winning_move(env)
    if w:
        return w

    b = blocking_move(env)
    if b:
        return b

    pi = np.array([1/7,1/7,1/7,1/7,1/7,1/7,1/7])
    return pick_action(env, pi, 1)
