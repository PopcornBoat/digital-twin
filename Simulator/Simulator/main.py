import numpy as np
from environment import NetworkSlicingEnv
from metrics import MetricsTracker
from config import Config

def test_random_policy(n_steps=10):
    """
    Test environment with random bandwidth allocation policy
    
    Args:
        n_steps (int): Number of steps to run
    """
    print("="*60)
    print("Testing Network Slicing Environment")
    print("="*60)
    
    # Create environment
    env = NetworkSlicingEnv(seed=Config.RANDOM_SEED)
    
    # Create metrics tracker
    tracker = MetricsTracker()
    
    # Reset environment
    state = env.reset()
    print(f"\nInitial state (packet arrivals): {state}")
    
    # Run simulation
    print(f"\nRunning {n_steps} steps with random policy...")
    
    for step in range(n_steps):
        # Random action: random bandwidth allocation
        # Ensure sum = 20 MHz
        action = np.random.dirichlet([1, 1, 1]) * 20  # MHz
        
        # Execute step
        next_state, reward, done, info = env.step(action)
        
        # Update metrics
        tracker.update(info, reward)
        
        # Print step info
        print(f"\nStep {step + 1}:")
        print(f"  Action (MHz): {action}")
        print(f"  Spectrum Efficiency: {info['spectrum_efficiency']:.4f}")
        print(f"  SSR: {info['ssr']}")
        print(f"  Utility: {info['utility']:.4f}")
        print(f"  Reward: {reward:.4f}")
        print(f"  Next state: {next_state}")
        
        state = next_state
    
    # Print summary
    tracker.print_summary()

def test_equal_allocation(n_steps=10):
    """
    Test environment with equal bandwidth allocation
    
    Args:
        n_steps (int): Number of steps to run
    """
    print("\n\n")
    print("="*60)
    print("Testing with Equal Bandwidth Allocation")
    print("="*60)
    
    # Create environment
    env = NetworkSlicingEnv(seed=Config.RANDOM_SEED)
    
    # Create metrics tracker
    tracker = MetricsTracker()
    
    # Reset environment
    state = env.reset()
    
    # Equal allocation: 20/3 MHz per slice
    action = np.array([20/3, 20/3, 20/3])
    
    print(f"\nFixed action (equal allocation): {action} MHz")
    print(f"\nRunning {n_steps} steps...")
    
    for step in range(n_steps):
        # Execute step
        next_state, reward, done, info = env.step(action)
        
        # Update metrics
        tracker.update(info, reward)
        
        # Print brief info
        print(f"Step {step + 1}: Utility={info['utility']:.4f}, "
              f"SSR={[f'{v:.3f}' for v in info['ssr'].values()]}, "
              f"Reward={reward:.4f}")
        
        state = next_state
    
    # Print summary
    tracker.print_summary()



if __name__ == "__main__":
    # Test 1: Random policy
    test_random_policy(n_steps=5)
    
    # Test 2: Equal allocation
    test_equal_allocation(n_steps=5)