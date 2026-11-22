"""Script to diagnose BatchNorm running stats and soft/hard gap on d=5, s0=100."""
import sys
import time
import torch
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy, evaluate_continuation_payoff
from dos.bounds import compute_lower_bound
from dos.config.loader import resolve_device

def main():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print(f"Device: {device}")
    
    d = 5
    s0 = 100.0
    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    K = 100.0
    T = 3.0
    N = 9
    seed = 1001

    simulator = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
    product = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

    # Train standard baseline 3005 steps
    g_train = torch.Generator(device=device.type).manual_seed(seed)
    train_cfg = {
        "training": {
            "steps_per_network": 3005,
            "batch_size": 8192,
            "lr": 0.001,
            "hidden_dims": None,
        }
    }
    
    print("\n--- Training baseline 3005 steps ---")
    t0 = time.time()
    policy = train_stopping_policy(simulator, product, train_cfg, train_generator=g_train)
    t_train = time.time() - t0
    print(f"Training time: {t_train:.2f} s")

    # Lower bound with standard eval mode
    g_lower = torch.Generator(device=device.type).manual_seed(seed + 10000)
    l_eval, se_eval, _ = compute_lower_bound(simulator, product, policy, k_l=4096000, batch_size=131072, generator=g_lower)
    print(f"Standard Eval-mode L_hat: {l_eval:.4f} +/- {1.96*se_eval:.4f} (SE: {se_eval:.4f})")

    # Item (iv): Held-out batch comparison: eval-mode vs batch-stats mode
    print("\n--- Held-out Batch Comparison (eval-mode vs batch-stats mode) ---")
    heldout_gen = torch.Generator(device=device.type).manual_seed(seed + 99999)
    heldout_paths = simulator.simulate_paths(65536, generator=heldout_gen)
    
    for n in range(N - 1, 0, -1):
        net = policy.networks[n]
        x_n = heldout_paths[:, n, :]
        y_n = product.state(n, x_n)
        g_n = product.payoff(n, x_n)
        
        with torch.no_grad():
            v_next, _ = evaluate_continuation_payoff(policy.networks, product, heldout_paths, n_start=n+1, N=N)
            
            # 1. Eval mode (running stats)
            net.eval()
            prob_eval = net(y_n)
            hard_eval = (prob_eval >= 0.5).float()
            obj_eval = torch.mean(g_n * hard_eval + v_next * (1.0 - hard_eval)).item()
            soft_obj = torch.mean(g_n * prob_eval + v_next * (1.0 - prob_eval)).item()
            soft_hard_gap = abs(soft_obj - obj_eval)
            
            # 2. Train mode (batch stats)
            net.train()
            prob_batch = net(y_n)
            hard_batch = (prob_batch >= 0.5).float()
            obj_batch = torch.mean(g_n * hard_batch + v_next * (1.0 - hard_batch)).item()
            net.eval()
            
            diff_decision = torch.mean(torch.abs(hard_eval - hard_batch)).item()
            
            print(f"Step n={n}: Obj(eval)={obj_eval:.4f}, Obj(batch)={obj_batch:.4f}, Diff_obj={obj_batch - obj_eval:+.4f}, Diff_decisions={diff_decision*100:.2f}%, Soft-Hard Gap={soft_hard_gap:.4f}")

if __name__ == "__main__":
    main()
