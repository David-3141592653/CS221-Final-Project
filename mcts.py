from nets import *
from environment import *
import numpy as np
import torch

class Node:
    def __init__(self, parent=None, prior=0.0, depth=0):
        self.parent = parent
        self.children = {}   # action -> Node

        self.N = 0
        self.W = 0.0         # total value
        self.P = prior
        self.depth  = depth

    def Q(self):
        return self.W / self.N if self.N > 0 else 0.0

class MCTS:
    def __init__(self, net, env, c_puct=1.5, sims=200, debug=False, eval=False):
        self.net = net
        self.c_puct = c_puct
        #print("c_puct type:", type(c_puct))

        self.sims = sims
        self.debug = debug
        self.eval = eval

    # --------------------------------------------------
    # SEARCH
    # --------------------------------------------------
    def search(self, env):
        """
        We store max depth of the tree just to look at how deep the tree ends up calculating
        A high difference between max and avg depth means the mcts was efficient,
        in that the model was able to focus primarily on one path.
        """
        max_depth = 0 # calculated as we go
        """avg_depth calculated after the tree is built"""
        
        self.root = Node()

        # expand root once
        policy, value = self._evaluate(env)
        self._expand(self.root, env, policy)

        for _ in range(self.sims):
            max_depth = max(max_depth, self._simulate(env))

        avg_depth = _average_depth(self.root)

        if self.debug:
            for a, child in self.root.children.items():
                print((a, "--> N:", child.N, "W:", child.W, "P:", child.P, "Q:", child.Q()))

        if self.eval:
            print("evaluation:", self.root.Q())

        return self._get_policy(self.root), max_depth, avg_depth

    # --------------------------------------------------
    # SINGLE SIMULATION
    # --------------------------------------------------
    def _simulate(self, env):
        node = self.root
        sim_env = self._clone(env)
        path = []

        if self.debug:
            print("ROOT ID:", id(self.root))

        while True:

            # ---------------------------
            # TERMINAL CHECK
            # ---------------------------
            if self._terminal(sim_env):

                if self.debug:
                    print("Terminal value reached")

                path.append((node, None))

                value = self._value(sim_env)
                self._backprop(path, value)
                return

            # ---------------------------
            # EXPAND LEAF
            # ---------------------------
            if len(node.children) == 0:
                policy, value = self._evaluate(sim_env)

                if node.N == 0:
                    self._expand(node, sim_env, policy)

                self._backprop(path, value)
                return

            # and now ... puct!!!
            assert len(node.children) > 0 or self._terminal(sim_env)
            action, next_node = self._select(node)
            assert next_node is node.children[action]

            if self.debug:
                print("simulation action:", action)

            sim_env.step(action)
            path.append((node, action))

            if self.debug:
                print("TREE PATH:", path)

            if self.debug:
                print("path length thus far:", len(path))

            node = next_node

        return len(path) # used for updating max_depth in search efficiency code

    # --------------------------------------------------
    # SELECTION (PUCT)
    # --------------------------------------------------
    def _select(self, node):
        best_score = -1e9
        best_action = None
        best_child = None

        sqrt_N = np.sqrt(node.N + 1e-8)

        for action, child in node.children.items():
          
            exploration = self.c_puct * child.P * sqrt_N / (1 + child.N)
            exploitation = child.Q()

            score = exploration + exploitation

            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child

    # --------------------------------------------------
    # EXPANSION
    # --------------------------------------------------
    def _expand(self, node, env, policy):
        legal = env.legal_actions()

        for a in legal:
            node.children[a] = Node(
                parent=node,
                prior=policy[a],
                depth=node.depth+1
            )
            if self.debug:
                print("EXPANDING:", a, id(node), "->", id(node.children[a]))

    # --------------------------------------------------
    # BACKPROP
    # --------------------------------------------------
    def _backprop(self, path, value):
        if self.debug:
            print("BACKPROP ROOT ID:", id(self.root))

            print("BACKPROP START VALUE:", value)
            for node, action in reversed(path):
                print("  node update:", value)

            # check for which actions have been picked
            if len(path) > 0:
                root_node, root_action = path[0]
                if root_node is self.root:
                    print("ROOT ACTION BACKPROP:", root_action)

            print("ROOT CHILD IDS:")
            for a, c in self.root.children.items():
                print(a, id(c), c.N)

        for node, action in reversed(path):

            if self.debug:
                print("UPDATING NODE:", action, id(node))

            node.N += 1
            node.W += value
            value = -value

    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------
    def _evaluate(self, env):
        state = torch.tensor(
            env.get_state(),
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            policy_logits, value = self.net(state)

        #print("POLICY LOGITS TYPE:", type(policy_logits))
        #print("VALUE TYPE:", type(value))

        policy = torch.softmax(policy_logits, dim=1)[0].cpu().numpy()
        value = value.item()

        # mask illegal moves
        legal = env.legal_actions()
        masked = np.zeros_like(policy)
        masked[legal] = policy[legal]

        s = masked.sum()
        if s > 0:
            masked /= s
        else:
            masked[legal] = 1.0 / len(legal)

        #print("MASKED TYPE:", type(policy_logits))
        #print("VALUE TYPE:", type(value))

        return masked, value

    # --------------------------------------------------
    # AVERAGE DEPTH
    # --------------------------------------------------
    def _average_depth(node):
        if len(node.children) == 0:
            return 1
            
        child_depths = [_average_depth(c) for c in node.children]
        return 1 + sum(child_depths) / len(child_depths)
    # --------------------------------------------------
    # TERMINAL
    # --------------------------------------------------
    def _terminal(self, env):
        return env.winner() is not None

    def _value(self, env):
        # value from current player's perspective
        return env.winner() * env.current_player * -1

    # --------------------------------------------------
    # CLONE
    # --------------------------------------------------
    def _clone(self, env):
        new_env = type(env)()
        new_env.board = env.board.copy()
        new_env.current_player = env.current_player
        return new_env

    # --------------------------------------------------
    # FINAL POLICY
    # --------------------------------------------------
    def _get_policy(self, root):
        visits = np.zeros(7)

        for a, child in root.children.items():
            visits[a] = child.N

        if visits.sum() == 0:
            legal = list(root.children.keys())
            if len(legal) == 0:
                return np.ones(7) / 7
            policy = np.zeros(7)
            policy[legal] = 1.0 / len(legal)
            return policy

        return visits / visits.sum()

# ==================================================
# MCTS TESTING
# ==================================================

# winning move miss issue (resolved - off-by-one error in tree value backprop):
def check_winning_move_miss(env, net_filepath):
    env = Connect4Env()

    # set up board
    env.board = env.board = np.zeros((env.ROWS, env.COLS), dtype=np.int8)

    env.step(3)  # X
    env.step(3)  # O

    env.step(0)  # X
    env.step(2)  # O

    env.step(3)  # X
    env.step(4)  # O

    env.step(2)  # X
    env.step(4)  # O

    env.step(2)  # X
    env.step(4)  # O

    env.step(4)  # X
    env.step(5)  # O

    print("legal:", env.legal_actions())

    # load network
    net = AlphaNet().to(device)
    checkpoint = torch.load(net_filepath, map_location=device)

    net.load_state_dict(checkpoint["state_dict"])

    mcts = MCTS(net, env, sims=100, debug=True)

    # choose move
    pi, _ = mcts.search(env)
    print(pi)
    move = int(np.argmax(env.legal_mask(pi)))

    print(f"AI plays: {move}")
    env.step(move)
    env.render()

def check_losing_move_miss(env):
    pass

#check_winning_move_miss(Connect4Env(), "/content/drive/MyDrive/AlphaConnects/AlphaConnect_epoch_460.pt")

# ==================================================
# SELF-PLAY
# ==================================================

def self_play(env, mcts, replay_buffer):
    state = env.reset()
    done = False
    game_history = []

    move_idx = 0

    while not done:

        # get policy
        pi, _ = mcts.search(env)

        # get temperature
        temp = get_temperature(move_idx)

        # get action
        action = pick_action(env, pi, temp)

        # update game history
        game_history.append((state.copy(), pi.copy(), env.current_player, env.legal_mask_array()))

        # next position
        state, done = env.step(action)

        move_idx += 1

    # now, update rewards based on who won
    winner = env.winner()

    for state, pi, player, legal_mask in game_history:

        # reward 0 for draw, 1 if you are the winner, -1 if you are the loser -
        # little trick here is just multiply
        reward = winner * player

        replay_buffer.push(state, pi, reward, legal_mask)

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
