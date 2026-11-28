import numpy as np
from collections import dequeue

class ReplayBuffer:
    def __init__(self, size=50000):
        self.buffer = deque(maxlen=size)

    def push(self, state, pi, reward, legal_mask):
        self.buffer.append((state, pi, reward, legal_mask))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, pi, reward, legal_mask = zip(*batch)

        return (
            np.array(state),
            np.array(pi),
            np.array(reward, dtype=np.float32),
            np.array(legal_mask, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)
