import numpy as np
import torch

class ReplayBuffer:
    """
    Research-grade Experience Replay Buffer for Deep RL.
    
    Pre-allocates numpy arrays for contiguous memory management, avoiding the 
    overhead of instantiating Python objects (like namedtuples) for every transition.
    This guarantees high-performance sampling during massive-scale training.
    """
    def __init__(self, capacity: int, state_dim: int, device: torch.device):
        self.capacity = capacity
        self.state_dim = state_dim
        self.device = device
        
        # Pre-allocate contiguous memory
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.bool_)
        
        self.ptr = 0
        self.size = 0
        
    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Stores a transition into the circular buffer."""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size: int):
        """Samples a batch of transitions uniformly and returns them as PyTorch tensors."""
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return (
            torch.FloatTensor(self.states[indices]).to(self.device),
            torch.LongTensor(self.actions[indices]).to(self.device),
            torch.FloatTensor(self.rewards[indices]).to(self.device),
            torch.FloatTensor(self.next_states[indices]).to(self.device),
            torch.BoolTensor(self.dones[indices]).to(self.device)
        )
        
    def __len__(self):
        return self.size

def verify_replay_buffer():
    """Unit tests for the Replay Buffer."""
    print("=" * 60)
    print("REPLAY BUFFER VERIFICATION")
    print("=" * 60)
    
    device = torch.device("cpu")
    buffer = ReplayBuffer(capacity=100, state_dim=5, device=device)
    
    # Assert initial state
    assert len(buffer) == 0, "Buffer should be empty initially."
    
    # Test pushing
    for i in range(10):
        state = np.random.rand(5)
        next_state = np.random.rand(5)
        buffer.push(state, i, float(i), next_state, False)
        
    assert len(buffer) == 10, "Buffer size should be 10."
    print("[SUCCESS] Successfully pre-allocated and pushed 10 transitions.")
    
    # Test capacity limits (circular overwrite)
    for i in range(150):
        state = np.random.rand(5)
        buffer.push(state, 1, 1.0, state, True)
        
    assert len(buffer) == 100, f"Buffer size should be capped at capacity (100). Got {len(buffer)}"
    print("[SUCCESS] Buffer correctly enforces circular capacity limit.")
    
    # Test batch sampling
    states, actions, rewards, next_states, dones = buffer.sample(batch_size=32)
    assert states.shape == (32, 5), "States tensor shape mismatch."
    assert actions.shape == (32, 1), "Actions tensor shape mismatch."
    assert rewards.shape == (32, 1), "Rewards tensor shape mismatch."
    assert dones.dtype == torch.bool, "Dones tensor dtype mismatch."
    print("[SUCCESS] Successfully sampled a random batch of PyTorch Tensors.")
    
    print("\n[SUCCESS] All replay buffer tests passed!")

if __name__ == "__main__":
    verify_replay_buffer()
