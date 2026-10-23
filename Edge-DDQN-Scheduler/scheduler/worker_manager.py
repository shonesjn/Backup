import time
import math
from typing import Dict, Any


class WorkerManager:

    def __init__(self):

        self.workers = {

            "Jetson-Orin": {
                "node_id": "Jetson-Orin",
                "cpu_utilization": 25,
                "gpu_utilization": 30,
                "memory_free_mb": 6144,
                "active_tasks": 1,
                "status": "online"
            },

            "Jetson-Nano": {
                "node_id": "Jetson-Nano",
                "cpu_utilization": 45,
                "gpu_utilization": 60,
                "memory_free_mb": 2048,
                "active_tasks": 2,
                "status": "online"
            },

            "Edge-Server-01": {
                "node_id": "Edge-Server-01",
                "cpu_utilization": 15,
                "gpu_utilization": 20,
                "memory_free_mb": 14336,
                "active_tasks": 0,
                "status": "online"
            }

        }

    def get_worker_states(self):

        now = time.time()

        for worker in self.workers.values():

            noise = math.sin(now) * 2

            worker["cpu_utilization"] = max(
                5,
                min(95, worker["cpu_utilization"] + noise)
            )

            worker["gpu_utilization"] = max(
                5,
                min(95, worker["gpu_utilization"] + noise)
            )

        return self.workers

    def assign_task(self, worker_id):

        worker = self.workers[worker_id]

        worker["active_tasks"] += 1
        worker["cpu_utilization"] += 5
        worker["gpu_utilization"] += 8

    def complete_task(self, worker_id):

        worker = self.workers[worker_id]

        worker["active_tasks"] -= 1

        worker["cpu_utilization"] = max(
            5,
            worker["cpu_utilization"] - 5
        )

        worker["gpu_utilization"] = max(
            5,
            worker["gpu_utilization"] - 8
        )


worker_manager = WorkerManager()