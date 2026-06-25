import numpy as np

class NumpyNetwork:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.01
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.01
        self.b2 = np.zeros(output_dim)

    def forward(self, x):
        self.h = np.maximum(0, x @ self.W1 + self.b1)
        self.out = self.h @ self.W2 + self.b2
        return self.out

    def backward(self, x, target, lr=0.001):
        pred = self.forward(x)
        d_out = 2 * (pred - target)
        d_W2 = self.h.reshape(-1, 1) @ d_out.reshape(1, -1)
        d_b2 = d_out
        d_h = d_out @ self.W2.T
        d_h[self.h <= 0] = 0
        d_W1 = x.reshape(-1, 1) @ d_h.reshape(1, -1)
        d_b1 = d_h
        self.W1 -= lr * d_W1
        self.b1 -= lr * d_b1
        self.W2 -= lr * d_W2
        self.b2 -= lr * d_b2
GRID_SIZE = 4
NUM_STATES = 16
NUM_ACTIONS = 4
GOAL = 15
START = 0

def step(state, action):
    row = state // 4
    col = state % 4
    if action == 0: row = max(row - 1, 0)
    elif action == 1: row = min(row + 1, 3)
    elif action == 2: col = max(col - 1, 0)
    elif action == 3: col = min(col + 1, 3)
    new_state = row * 4 + col
    reward = 1 if new_state == GOAL else 0
    done = new_state == GOAL
    return new_state, reward, done
def state_to_input(state):
    x = np.zeros(16)
    x[state] = 1.0
    return x
def choose_action(state,epsilon,network):
    if epsilon >np.random.random():
        return np.random.randint(0,4)
    else:
       return np.argmax(network.forward(state_to_input(state)))
episodes = 1000
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.01
network = NumpyNetwork(16, 32, 4)
for episode in range(episodes):
    state=START
    done=False
    steps=0
    while not done and steps<200:
        action=choose_action(state,epsilon,network)
        next_state,reword,done=step(state,action)
        forward=network.forward(state_to_input(next_state))
        target_vec = network.forward(state_to_input(state)).copy()
        target_vec[action] = reword + gamma * np.max(forward)
        network.backward(state_to_input(state), target_vec)
        steps +=1
        state=next_state
    epsilon=max(epsilon*epsilon_decay,epsilon_min)
    if episode % 100 == 0:
        print(f"Episode {episode}, epsilon: {epsilon:.3f}")
print("\nQ-values for each state:")
for s in range(16):
    q = network.forward(state_to_input(s))
    print(f"State {s:2d}: {q}")