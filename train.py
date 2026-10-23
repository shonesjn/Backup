from env import EdgeEnv
from dqn import DQN
from replay_buffer import ReplayBuffer

import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import psutil
import os

process = psutil.Process(os.getpid())

print("RAM Usage:", process.memory_info().rss / 1024 / 1024, "MB")
print("Before DQN:", process.memory_info().rss / 1024 / 1024, "MB")

env = EdgeEnv()

policy_net = DQN()
target_net = DQN()
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.Adam(policy_net.parameters(), lr=0.001)

buffer = ReplayBuffer(capacity=5000)

gamma = 0.95
batch_size = 64
episodes = 500
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995
target_update = 20

reward_history = []
epsilon_history = []
failure_history = []
reject_history = []
qos_history = []
memory_history = []
temperature_history = []
power_history = []
action_counts = [0, 0, 0]
q_time_history = []


for episode in range(episodes):

    state, _ = env.reset()

    total_reward = 0
    episode_failure = 0
    episode_reject = 0
    episode_qos = 0
    episode_memory = 0
    episode_temperature = 0
    episode_power = 0

    for step in range(50):

        state_tensor = torch.FloatTensor(state)

        start_q = time.perf_counter()

        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = policy_net(state_tensor)
                action = torch.argmax(q_values).item()

        end_q = time.perf_counter()
        q_time_history.append((end_q - start_q) * 1000)

        action_counts[action] += 1

        next_state, reward, done, _, info = env.step(action)

        buffer.push(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

        episode_failure += info["failure_ratio"]
        episode_reject += info["reject_ratio"]
        episode_qos += info["qos_ratio"]
        episode_memory += info["memory_ratio"]
        episode_temperature += info["avg_temperature"]
        episode_power += info["avg_power"]

        if len(buffer) >= batch_size:

            (states, actions, rewards, next_states, dones) = buffer.sample(batch_size)

            states = torch.FloatTensor(np.array(states))
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(np.array(next_states))
            dones = torch.FloatTensor(dones)

            current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()

            with torch.no_grad():
                # Double DQN: action selection via policy_net, action evaluation via target_net
                next_state_actions = policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = target_net(next_states).gather(1, next_state_actions).squeeze()
                target_q = rewards + gamma * next_q * (1 - dones)

            loss = nn.MSELoss()(current_q, target_q)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    if episode % target_update == 0:
        target_net.load_state_dict(policy_net.state_dict())

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    reward_history.append(total_reward)
    epsilon_history.append(epsilon)
    failure_history.append(episode_failure / 50)
    reject_history.append(episode_reject / 50)
    qos_history.append(episode_qos / 50)
    memory_history.append(episode_memory / 50)
    temperature_history.append(episode_temperature / 50)
    power_history.append(episode_power / 50)

    if episode % 20 == 0:
        print(
            f"Episode {episode}"
            f" | Reward {total_reward:.2f}"
            f" | Failure {failure_history[-1]:.3f}"
            f" | Reject {reject_history[-1]:.3f}"
            f" | QoS {qos_history[-1]:.3f}"
            f" | Memory {memory_history[-1]:.3f}"
            f" | Temp {temperature_history[-1]:.2f}"
            f" | Power {power_history[-1]:.3f}"
            f" | Epsilon {epsilon:.3f}"
        )


# =========================================
# REWARD GRAPH
# =========================================

window = 20
moving_avg = np.convolve(reward_history, np.ones(window) / window, mode="valid")

plt.figure(figsize=(10, 5))
plt.plot(moving_avg)
plt.title("Reward vs Episode")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid()
plt.savefig("reward_curve.png")
plt.close()


# =========================================
# EPSILON GRAPH
# =========================================

plt.figure(figsize=(10, 5))
plt.plot(epsilon_history)
plt.title("Epsilon vs Episode")
plt.xlabel("Episode")
plt.ylabel("Epsilon")
plt.grid()
plt.savefig("epsilon_curve.png")
plt.close()


# =========================================
# SYSTEM METRICS GRAPH
# =========================================

plt.figure(figsize=(10, 5))
plt.plot(failure_history, label="Failure")
plt.plot(reject_history, label="Reject")
plt.plot(qos_history, label="QoS")
plt.plot(memory_history, label="Memory")
plt.legend()
plt.grid()
plt.title("System Metrics")
plt.xlabel("Episode")
plt.ylabel("Ratio")
plt.savefig("metrics_curve.png")
plt.close()


# =========================================
# TEMPERATURE GRAPH
# =========================================



# =========================================
# POWER GRAPH
# =========================================




# =========================================
# ACTION / POLICY USAGE GRAPH
# =========================================

total_actions = sum(action_counts)
policy_percentages = [100 * x / total_actions for x in action_counts]

plt.figure(figsize=(8, 5))
plt.bar(["Closest", "LB", "LI"], policy_percentages)
plt.ylabel("Percentage (%)")
plt.title("Policy Usage")
plt.savefig("policy_usage.png")
plt.close()


# =========================================
# Q-VALUE INFERENCE TIME GRAPH
# =========================================

avg_q_time = np.mean(q_time_history)

plt.figure(figsize=(8, 5))
plt.plot(q_time_history)
plt.title("Q-Value Inference Time")
plt.xlabel("Decision")
plt.ylabel("Time (ms)")
plt.grid()
plt.savefig("q_inference_time.png")
plt.close()


# =========================================
# MODEL SAVE
# =========================================

torch.save(policy_net.state_dict(), "dqn_model.pth")

print("\nTraining Complete")
print(f"\nAverage Q-value inference time = {avg_q_time:.4f} ms")
print("\nPolicy Distribution")
print(f"Closest : {policy_percentages[0]:.2f}%")
print(f"LB      : {policy_percentages[1]:.2f}%")
print(f"LI      : {policy_percentages[2]:.2f}%")


# =========================================
# LAMBDA ANALYSIS & MULTI-SEED EVALUATION
# =========================================

lambdas = [20, 40, 60, 80, 100]
seeds = [42, 43, 44, 45, 46]
num_steps_eval = 100

policy_labels = {0: "Closest", 1: "LB", 2: "LI", 3: "DDQN"}
colors = {0: "steelblue", 1: "darkorange", 2: "seagreen", 3: "crimson"}

# Dictionaries to store mean and std across seeds: {policy_id: [val_lam20, val_lam40, ...]}
cpu_means, cpu_stds = {p: [] for p in range(4)}, {p: [] for p in range(4)}
memory_means, memory_stds = {p: [] for p in range(4)}, {p: [] for p in range(4)}
temperature_means, temperature_stds = {p: [] for p in range(4)}, {p: [] for p in range(4)}
power_means, power_stds = {p: [] for p in range(4)}, {p: [] for p in range(4)}
latency_means, latency_stds = {p: [] for p in range(4)}, {p: [] for p in range(4)}
throughput_means, throughput_stds = {p: [] for p in range(4)}, {p: [] for p in range(4)}
reward_means, reward_stds = {p: [] for p in range(4)}, {p: [] for p in range(4)}

best_policy_per_lambda = []

policy_net.eval()

for lam in lambdas:
    env_eval = EdgeEnv()
    env_eval.lambda_rate = lam

    lam_reward_means = []

    for policy_id in range(4):
        seed_cpu = []
        seed_mem = []
        seed_temp = []
        seed_pow = []
        seed_lat = []
        seed_th = []
        seed_rewards = []

        for seed in seeds:
            state, _ = env_eval.reset(seed=seed)
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)

            cpu_tmp = []
            mem_tmp = []
            temp_tmp = []
            pow_tmp = []
            lat_tmp = []
            th_tmp = []
            total_reward = 0.0

            for _ in range(num_steps_eval):
                if policy_id in [0, 1, 2]:
                    action = policy_id
                else:
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(state)
                        q_vals = policy_net(state_tensor)
                        action = torch.argmax(q_vals).item()

                next_state, reward, _, _, info = env_eval.step(action)
                total_reward += reward

                cpu_tmp.append(info["avg_cpu"])
                mem_tmp.append(info["avg_memory"])
                temp_tmp.append(info["avg_temperature"])
                pow_tmp.append(info["avg_power"])
                lat_tmp.append(info["avg_latency"])
                th_tmp.append(info["avg_throughput"])

                state = next_state

            seed_cpu.append(np.mean(cpu_tmp))
            seed_mem.append(np.mean(mem_tmp))
            seed_temp.append(np.mean(temp_tmp))
            seed_pow.append(np.mean(pow_tmp))
            seed_lat.append(np.mean(lat_tmp))
            seed_th.append(np.mean(th_tmp))
            seed_rewards.append(total_reward / num_steps_eval)

        # Record mean and std across seeds for this policy at this lambda
        cpu_means[policy_id].append(np.mean(seed_cpu))
        cpu_stds[policy_id].append(np.std(seed_cpu))

        memory_means[policy_id].append(np.mean(seed_mem))
        memory_stds[policy_id].append(np.std(seed_mem))

        temperature_means[policy_id].append(np.mean(seed_temp))
        temperature_stds[policy_id].append(np.std(seed_temp))

        power_means[policy_id].append(np.mean(seed_pow))
        power_stds[policy_id].append(np.std(seed_pow))

        latency_means[policy_id].append(np.mean(seed_lat))
        latency_stds[policy_id].append(np.std(seed_lat))

        throughput_means[policy_id].append(np.mean(seed_th))
        throughput_stds[policy_id].append(np.std(seed_th))

        reward_means[policy_id].append(np.mean(seed_rewards))
        reward_stds[policy_id].append(np.std(seed_rewards))

        lam_reward_means.append(np.mean(seed_rewards))

    best_action = int(np.argmax(lam_reward_means))
    best_policy_per_lambda.append(best_action)


def save_lambda_graph(mean_dict, std_dict, lambdas, ylabel, title, filename):
    plt.figure(figsize=(9, 5.5))
    for policy_id in range(4):
        means = np.array(mean_dict[policy_id])
        stds = np.array(std_dict[policy_id])
        plt.plot(lambdas, means, marker="o", linewidth=2, label=policy_labels[policy_id], color=colors[policy_id])
        plt.fill_between(lambdas, means - stds, means + stds, color=colors[policy_id], alpha=0.15)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Lambda (Arrival Rate)", fontsize=11)
    plt.ylabel(ylabel, fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


save_lambda_graph(cpu_means, cpu_stds, lambdas, "CPU Utilization (%)", "CPU Utilization vs Lambda (Mean ± Std)", "cpu_vs_lambda.png")
save_lambda_graph(memory_means, memory_stds, lambdas, "Memory Utilization (%)", "Memory Utilization vs Lambda (Mean ± Std)", "memory_vs_lambda.png")
save_lambda_graph(temperature_means, temperature_stds, lambdas, "Temperature (°C)", "Temperature vs Lambda (Mean ± Std)", "temperature_vs_lambda.png")
save_lambda_graph(power_means, power_stds, lambdas, "Power (W)", "Power vs Lambda (Mean ± Std)", "power_vs_lambda.png")
save_lambda_graph(latency_means, latency_stds, lambdas, "Latency (ms)", "Latency vs Lambda (Mean ± Std)", "latency_vs_lambda.png")
save_lambda_graph(throughput_means, throughput_stds, lambdas, "Throughput", "Throughput vs Lambda (Mean ± Std)", "throughput_vs_lambda.png")
save_lambda_graph(reward_means, reward_stds, lambdas, "Average Reward", "Best Policy Reward vs Lambda (Mean ± Std)", "best_policy_vs_lambda.png")

print("\nLambda Analysis Results (Across 5 Evaluation Seeds - Mean ± Std)")
for i, lam in enumerate(lambdas):
    print(f"\nLambda = {lam}")
    for policy_id in range(4):
        print(
            f"  {policy_labels[policy_id]:8s} | "
            f"CPU: {cpu_means[policy_id][i]:.2f}±{cpu_stds[policy_id][i]:.2f}  "
            f"Mem: {memory_means[policy_id][i]:.2f}±{memory_stds[policy_id][i]:.2f}  "
            f"Temp: {temperature_means[policy_id][i]:.2f}±{temperature_stds[policy_id][i]:.2f}  "
            f"Power: {power_means[policy_id][i]:.3f}±{power_stds[policy_id][i]:.3f}  "
            f"Latency: {latency_means[policy_id][i]:.2f}±{latency_stds[policy_id][i]:.2f}  "
            f"Throughput: {throughput_means[policy_id][i]:.2f}±{throughput_stds[policy_id][i]:.2f}  "
            f"Reward: {reward_means[policy_id][i]:.2f}±{reward_stds[policy_id][i]:.2f}"
        )
    print(f"  Best Policy: {policy_labels[best_policy_per_lambda[i]]}")

print("\nSaved all research graphs.")