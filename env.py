import gymnasium as gym
from gymnasium import spaces
import numpy as np


class EdgeEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=1000,
            shape=(18,),
            dtype=np.float32
        )

        self.lambda_rate = 50

        self.max_throughput = 30

    def reset(
        self,
        seed=None,
        options=None
    ):

        self.cpu = np.random.uniform(
            20,
            50,
            size=3
        )

        self.memory = np.random.uniform(
            20,
            50,
            size=3
        )

        self.temperature = np.random.uniform(
            35,
            50,
            size=3
        )

        self.queue = np.random.poisson(
            10,
            size=3
        ).astype(float)

        self.latency = np.random.uniform(
            5,
            20,
            size=3
        )

        self.throughput = np.random.uniform(
            20,
            30,
            size=3
        )

        self.power = (

            5

            +

            5 * (self.cpu / 100)

        )

        state = np.concatenate(
            [
                self.cpu,
                self.memory,
                self.temperature,
                self.queue,
                self.latency,
                self.throughput
            ]
        ).astype(np.float32)

        return state, {}

    def step(
        self,
        action
    ):

        arrivals = np.random.poisson(
            self.lambda_rate
        )

        arrivals_per_node = np.zeros(
            3
        )

        if action == 0:

            arrivals_per_node[0] = arrivals

        elif action == 1:

            arrivals_per_node[:] = (
                arrivals / 3
            )

        elif action == 2:

            impedance = (

                0.25 * self.cpu

                +

                0.20 * self.memory

                +

                0.20 * self.queue

                +

                0.20 * self.latency

                +

                0.15 * self.temperature

            )

            best_node = np.argmin(
                impedance
            )

            arrivals_per_node[
                best_node
            ] = arrivals

        service = self.throughput.copy()

        self.queue = (

            self.queue

            +

            arrivals_per_node

            -

            service

        )

        self.queue = np.maximum(
            self.queue,
            0
        )

        utilization = np.minimum(

            self.queue

            /

            100,

            1.0

        )

        self.cpu = ( 20

            +

            80 * utilization

        )

        self.cpu = np.clip(
            self.cpu,
            0,
            100
        )

        self.memory = (

            20

            +

            0.3 * self.cpu

            +

            0.5 * self.queue

        )

        self.memory = np.clip(
            self.memory,
            0,
            100
        )

        self.temperature = (

            35

            +

            0.5 * self.cpu

        )

        self.temperature = np.clip(
            self.temperature,
            35,
            90
        )

        self.latency = (

            5

            +

            0.3 * self.queue

            +

            0.1 * self.cpu

        )

        self.throughput = (

            self.max_throughput

            -

            0.1 * self.cpu

        )

        self.throughput = np.clip(

            self.throughput,

            10,

            self.max_throughput

        )

        self.power = (

            5

            +

            5 * (self.cpu / 100)

        )

        failed_nodes = np.sum(
            self.queue > 100
        )

        rejected_nodes = np.sum(
            self.cpu > 95
        )

        qos_violations = np.sum(
            self.latency > 50
        )

        memory_violations = np.sum(
            self.memory > 90
        )

        q_f = failed_nodes / 3.0
        q_r = rejected_nodes / 3.0
        q_qos = qos_violations / 3.0
        q_mem = memory_violations / 3.0

        penalty_violations = 25.0 * (q_f + q_r + q_qos + q_mem)
        avg_lat = np.mean(self.latency)
        avg_cpu_val = np.mean(self.cpu)
        avg_temp = np.mean(self.temperature)
        avg_pwr = np.mean(self.power)
        cpu_imbalance = np.std(self.cpu)

        reward = (
            100.0
            - penalty_violations
            - 0.3 * avg_lat
            - 0.2 * avg_cpu_val
            - 0.2 * (avg_temp - 35.0)
            - 0.5 * avg_pwr
            - 0.2 * cpu_imbalance
        )

        state = np.concatenate(
            [
                self.cpu,
                self.memory,
                self.temperature,
                self.queue,
                self.latency,
                self.throughput
            ]
        ).astype(np.float32)

        terminated = False

        truncated = False

        info = {

            "arrivals": arrivals,

            "failure_ratio": q_f,

            "reject_ratio": q_r,

            "qos_ratio": q_qos,

            "memory_ratio": q_mem,

            "avg_cpu": np.mean(
                self.cpu
            ),

            "avg_memory": np.mean(
                self.memory
            ),

            "avg_temperature": np.mean(
                self.temperature
            ),

            "avg_latency": np.mean(
                self.latency
            ),

            "avg_throughput": np.mean(
                self.throughput
            ),

            "avg_power": np.mean(
                self.power
            )

        }

        return (

            state,

            reward,

            terminated,

            truncated,

            info

        )