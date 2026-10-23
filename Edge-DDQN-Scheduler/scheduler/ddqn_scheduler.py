from typing import Dict


class DDQNScheduler:

    def __init__(self):

        print("DDQN Scheduler Initialized")

    def compute_q(self, task, worker):

        print(f"\nCalculating Q-value for {worker['node_id']}")
        print(f"CPU Utilization : {worker['cpu_utilization']}")
        print(f"GPU Utilization : {worker['gpu_utilization']}")
        print(f"Memory Free     : {worker['memory_free_mb']}")
        print(f"Active Tasks    : {worker['active_tasks']}")

        cpu = (100 - worker["cpu_utilization"]) / 100

        gpu = (100 - worker["gpu_utilization"]) / 100

        mem = worker["memory_free_mb"] / (
            task["memory"] + 1
        )

        score = 0.4 * cpu + 0.4 * gpu + 0.2 * mem

        score -= worker["active_tasks"] * 0.1

        print(f"Q Value = {score:.4f}")

        return score

    def select_worker(self, task, workers):

        q_values = {}

        for worker_id, worker in workers.items():

            if worker["status"] == "online":

                q_values[worker_id] = self.compute_q(
                    task,
                    worker
                )

        best = max(q_values, key=q_values.get)

        return best, q_values


ddqn_scheduler = DDQNScheduler()