# Edge-DDQN-Scheduler

An Edge-DDQN (Double Deep Q-Network) Video Offloading Scheduler Server written in Python. It receives real-time multi-stream JPEG video frames over WebSocket from web clients (such as `fw-client`), performs node allocation, and streams back real-time object detection results and performance metrics.

---

## Directory Structure

```text
Edge-DDQN-Scheduler/
│
├── scheduler/
│   ├── __init__.py
│   ├── server.py
│   ├── websocket_server.py
│   └── config.py
│
├── requirements.txt
│
└── README.md
```

---

## Installation & Setup

1. **Navigate to project folder:**
   ```bash
   cd Edge-DDQN-Scheduler
   ```

2. **Create virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Server

Start the server using either method:

### Method A: Run via module
```bash
python -m scheduler.server
```

### Method B: Run script directly
```bash
python scheduler/server.py
```

By default, the server listens on **`ws://0.0.0.0:9998`**.

---

## Configuration

Environment variables can be set to override default settings:

| Environment Variable | Default | Description |
|----------------------|---------|-------------|
| `SCHEDULER_HOST` | `0.0.0.0` | Host IP address to bind server |
| `SCHEDULER_PORT` | `9998` | WebSocket server port |
| `MIN_LATENCY_MS` | `8.0` | Minimum simulated inference latency (ms) |
| `MAX_LATENCY_MS` | `25.0` | Maximum simulated inference latency (ms) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## WebSocket API Contract

- **Endpoint**: `ws://<HOST>:9998/ws/<streamId>`
- **Input Payload**: Binary JPEG image frames (`bytes`)
- **Output Payload**: JSON string containing detection boxes and metrics:

```json
{
  "streamId": "user1",
  "timestamp": 1722440000.123,
  "inferenceLatencyMs": 14.52,
  "nodeName": "Jetson-Orin-Nano",
  "detections": [
    {
      "x": 0.25,
      "y": 0.30,
      "dx": 0.15,
      "dy": 0.20,
      "label": "person",
      "confidence": 0.89
    }
  ]
}
```
