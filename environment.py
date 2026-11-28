import numpy as np

class Connect4Env:
    ROWS = 6
    COLS = 7

    def __init__(self):
        self.reset()

    def reset(self):
        self.board = np.zeros((self.ROWS, self.COLS), dtype=np.int8)
        self.current_player = 1
        self.move_history = [] # exists exclusively for running the oracle
        return self.get_state()

    # no perspective flipping
    def get_state(self):
        return np.stack([
            (self.board == self.current_player).astype(np.float32),
            (self.board == -self.current_player).astype(np.float32)
        ])

    def legal_actions(self):
        return [c for c in range(self.COLS) if self.board[0, c] == 0]

    def legal_mask_array(self):
        mask = np.zeros(self.COLS, dtype=np.float32)
        mask[self.legal_actions()] = 1.0
        return mask

    def legal_mask_no_normalize(self, pi):
        legal = self.legal_actions()
        masked = np.zeros_like(pi)
        masked[legal] = pi[legal]

        return masked

    def normalize(self, masked, legal):
        s = np.sum(masked)
        if s > 0:
            masked = masked / s
        else:
            masked[legal] = 1.0 / len(legal)

        return masked

    def legal_mask(self, pi):
        return self.normalize(self.legal_mask_no_normalize(pi), self.legal_actions())

    def step(self, action):

        if action not in self.legal_actions():
            raise ValueError("Illegal move")

        # place piece
        for r in reversed(range(self.ROWS)):
            if self.board[r, action] == 0:
                self.board[r, action] = self.current_player
                break

        self.current_player *= -1

        # again, update this solely for the oracle
        self.move_history.append(action)

        if self.finished():
            return self.get_state(), True
        else:
            return self.get_state(), False

    def check_win(self, player):

        for r in range(self.ROWS):
            for c in range(self.COLS - 3):
                if all(self.board[r, c+i] == player for i in range(4)):
                    return True

        for r in range(self.ROWS - 3):
            for c in range(self.COLS):
                if all(self.board[r+i, c] == player for i in range(4)):
                    return True

        for r in range(self.ROWS - 3):
            for c in range(self.COLS - 3):
                if all(self.board[r+i, c+i] == player for i in range(4)):
                    return True

        for r in range(3, self.ROWS):
            for c in range(self.COLS - 3):
                if all(self.board[r-i, c+i] == player for i in range(4)):
                    return True

        return False

    def winner(self):
        if self.check_win(1):
            return 1
        elif self.check_win(-1):
            return -1
        elif len(self.legal_actions()) == 0:
            return 0

        return None

    def finished(self):
        return self.winner() is not None

    def render(self):
        for row in self.board:
            line = []

            for cell in row:
                if cell == 1:
                    line.append(f"🔴")      # Player 1
                elif cell == -1:
                    line.append(f"🟡")   # Player 2
                else:
                    line.append(f"🔵")     # Empty slot

            print(" ".join(line))

        print()
