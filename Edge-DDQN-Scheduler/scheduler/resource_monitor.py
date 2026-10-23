import random
import threading
import time

from worker_manager import worker_manager


class ResourceMonitor:

    def __init__(self):

        self.running = False

    def update_resources(self):

        while self.running:

            workers = worker_manager.workers

            for worker in workers.values():

                # Simulate CPU changes
                worker["cpu_utilization"] = max(
                    5,
                    min(
                        95,
                        worker["cpu_utilization"] +
                        random.uniform(-3, 3)
                    )
                )

                # Simulate GPU changes
                worker["gpu_utilization"] = max(
                    5,
                    min(
                        95,
                        worker["gpu_utilization"] +
                        random.uniform(-4, 4)
                    )
                )

                # Simulate Memory
                worker["memory_free_mb"] = max(
                    512,
                    worker["memory_free_mb"] +
                    random.randint(-100, 100)
                )

                # Simulate Temperature
                worker["temperature"] = round(
                    40 + worker["gpu_utilization"] * 0.35,
                    1
                )

                # Simulate Power Consumption
                worker["power"] = round(
                    5 + worker["cpu_utilization"] * 0.12,
                    2
                )

            time.sleep(2)
            print("\n===== Resource Monitor =====")

            for worker in workers.values():

                print(
                    worker["node_id"],
                    "CPU:", round(worker["cpu_utilization"], 1),
                    "GPU:", round(worker["gpu_utilization"], 1),
                    "MEM:", worker["memory_free_mb"],
                    "TEMP:", worker["temperature"],
                    "POWER:", worker["power"]
                )

    def start(self):

        self.running = True

        thread = threading.Thread(
            target=self.update_resources,
            daemon=True
        )

        thread.start()

    def stop(self):

        self.running = False


resource_monitor = ResourceMonitor()