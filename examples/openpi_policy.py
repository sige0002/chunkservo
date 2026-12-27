"""Optional openpi-client integration check with a synthetic local WebSocket reply."""

from threading import Thread

import numpy as np
from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from websockets.sync.server import serve

from chunkservo import Limits, Planner, joint_positions


def main():
    # Example action layout [six joints, grip, six joints, grip].
    positions = np.linspace(np.zeros(12), np.linspace(-0.1, 0.1, 12), 31, dtype=np.float32)
    reply = np.zeros((31, 14), dtype=np.float32)
    reply[:, :6] = positions[:, :6]
    reply[:, 7:13] = positions[:, 6:]
    reply[10:, 6] = 1
    reply[20:, 13] = 1

    def handle(socket):
        socket.send(msgpack_numpy.packb({}))
        observed = msgpack_numpy.unpackb(socket.recv())
        assert observed["state"].shape == (14,)
        socket.send(msgpack_numpy.packb({"actions": reply}))

    # The real client talks only to a short-lived server on this computer.
    with serve(handle, "127.0.0.1", 0) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            client = WebsocketClientPolicy("127.0.0.1", port=server.socket.getsockname()[1])
            result = client.infer({"state": np.zeros(14, dtype=np.float32)})
        finally:
            server.shutdown()
            worker.join()

    q = joint_positions(result, key="actions", width=14, axes=[*range(6), *range(7, 13)])
    np.testing.assert_array_equal(q, positions)
    planner = Planner(np.zeros(12), Limits(2.0, 12.0, 160.0), terminal="target", knot_dt=0.02)
    update = planner.submit(q, observed_at=0.0, now=0.10, period=0.02)
    assert update.accepted and update.skipped == 5 and planner.sample(0.6).holding
    print(
        "openpi",
        result["actions"].shape,
        "->",
        q.shape,
        "skipped",
        update.skipped,
        "rest",
        update.rest_at,
    )


if __name__ == "__main__":
    main()
