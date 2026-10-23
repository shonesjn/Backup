from worker_manager import worker_manager
from ddqn_scheduler import ddqn_scheduler


def schedule_task(task):

    print("\n========== NEW TASK RECEIVED ==========")

    if hasattr(task, "dict"):
        task = task.dict()

    print("Task:", task)

    workers = worker_manager.get_worker_states()

    print("\nCurrent Worker States:")
    for worker_id, state in workers.items():
        print(f"{worker_id}: {state}")

    worker_id, q_values = ddqn_scheduler.select_worker(task, workers)

    print("\nQ Values:")
    for node, q in q_values.items():
        print(f"{node}: {q:.4f}")

    print(f"\nSelected Worker: {worker_id}")

    worker_manager.assign_task(worker_id)

    print("\nUpdated Worker State:")
    print(workers[worker_id])

    return {
        "status": "success",
        "assigned_node": worker_id,
        "scheduler": "DDQN",
        "q_values": q_values,
        "worker": workers[worker_id]
    }