from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn
import os
print("Current Working Directory:", os.getcwd())
os.makedirs("received_frames", exist_ok=True)

frame_counter = 0
app = FastAPI()


class ConnectionManager:

    def __init__(self):
        self.active_connections = {}

    async def connect(self, user_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active_connections[user_id] = websocket
        print(f"[+] Client connected: {user_id}")

    def disconnect(self, user_id: str):
        if user_id in self.active_connections:
            del self.active_connections[user_id]
        print(f"[-] Client disconnected: {user_id}")

    async def send_message(self, user_id: str, message: str):
        if user_id in self.active_connections:
            await self.active_connections[user_id].send_text(message)


manager = ConnectionManager()


@app.websocket("/ws/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str):
    await manager.connect(user_id, websocket)
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"]:
                global frame_counter
                frame_counter += 1
                filename = f"received_frames/frame_{frame_counter}.jpg"
                print(f"Saving {filename}")
                with open(filename, "wb") as f:
                    f.write(message["bytes"])
                print("Frame saved successfully")
                await websocket.send_json({
                    "status": "received"
                })
            elif "text" in message:
                await websocket.send_json({
                    "status": "received"
                })
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(user_id)


if __name__ == "__main__":

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=9998
    )