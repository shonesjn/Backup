from fastapi import FastAPI
from pydantic import BaseModel
from resource_monitor import resource_monitor
from dispatcher import schedule_task

app = FastAPI()

resource_monitor.start()

class Task(BaseModel):

    task_id: str

    model_name: str

    cpu: float

    gpu: float

    memory: float

    deadline: float


@app.get("/")
def home():

    return {

        "message": "Edge DDQN Scheduler Running"

    }


@app.post("/schedule")
def schedule(task: Task):

    return schedule_task(task)