import torch
import psutil
import os

from dqn import DQN

model = DQN()

model.load_state_dict(
    torch.load("dqn_model.pth")
)

process = psutil.Process(
    os.getpid()
)

print(
    process.memory_info().rss
    /1024/1024
)