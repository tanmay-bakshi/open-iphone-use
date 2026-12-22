"""Per-phone worker subprocess isolation for CoreDevice backends.

PyTCP's rootless userspace TCP/IP stack (used for USB RSD tunnels) is a process-global singleton.
Running each phone's CoreDeviceBackend in its own child process gives every USB (and Wi-Fi) phone
an isolated network stack, event loop and crash boundary while keeping one server, Web UI and MCP
endpoint.
"""
import argparse
from collections import deque
import contextlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid

from .core import MAX_FRAME

# Maximum serialized JSON header size (action results can carry a base64 full JPEG up to ~5.5 MiB).
MAX_HEADER = 16 * 1024 * 1024
FRAME_META_LIMIT = 256
SOCKET_BUFFER = 2 * 1024 * 1024
STATUS_POLL_SECONDS = 0.1
SHUTDOWN_WAIT_SECONDS = 20.0
TERMINATE_WAIT_SECONDS = 5.0
REQUEST_TIMEOUT_SECONDS = 95.0
WORKER_RESTART_SECONDS = 2.0


def _tune_socket(sock):
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, opt, SOCKET_BUFFER)


def _read_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


class Channel:
    """Thread-safe length-prefixed JSON + optional binary payload channel over a stream socket."""

    def __init__(self, sock):
        self.sock = sock
        self._write_lock = threading.Lock()
        _tune_socket(sock)

    def send(self, message, payload=b""):
        header = dict(message)
        if payload:
            header["payload_len"] = len(payload)
        encoded = json.dumps(header).encode("utf-8")
        if len(encoded) > MAX_HEADER:
            raise ValueError("Worker message header too large")
        if len(payload) > MAX_FRAME:
            raise ValueError("Worker payload exceeds maximum frame size")
        packet = struct.pack("!I", len(encoded)) + encoded + payload
        with self._write_lock:
            self.sock.sendall(packet)

    def recv(self):
        prefix = _read_exact(self.sock, 4)
        if prefix is None:
            return None, b""
        (header_len,) = struct.unpack("!I", prefix)
        if not 0 < header_len <= MAX_HEADER:
            raise ValueError("Invalid worker message header size")
        raw_header = _read_exact(self.sock, header_len)
        if raw_header is None:
            return None, b""
        message = json.loads(raw_header.decode("utf-8"))
        if not isinstance(message, dict):
            raise ValueError("Invalid worker message format")
        payload_len = message.pop("payload_len", 0)
        if type(payload_len) is not int or not 0 <= payload_len <= MAX_FRAME:
            raise ValueError("Invalid worker payload size")
        payload = b""
        if payload_len:
            payload = _read_exact(self.sock, payload_len)
            if payload is None:
                return None, b""
        return message, payload

    def close(self):
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self.sock.close()


class WorkerBackend:
    """Parent-side proxy presenting one isolated CoreDevice worker subprocess as a Device backend."""

    RETRY_SECONDS = WORKER_RESTART_SECONDS

    def __init__(self, device, udid, command_factory=None):
        self.device = device
        self.udid = udid
        self.command_factory = command_factory or _default_command
        self._lock = threading.Lock()
        self._pending = {}
        self._frame_times = deque(maxlen=FRAME_META_LIMIT)
        self._next_frame_id = None
        self._channel = None
        self._process = None
        self._closed = False
        self._status = dict(
            connection=None,
            max_bitrate=None,
            udid=udid,
            connected=False,
            hid_available=False,
            captureActive=False,
            sharing_active=False,
            error="Starting CoreDevice worker",
        )
        self.label = "Not connected: Starting CoreDevice worker"
        self._thread = threading.Thread(target=self._supervise, daemon=True, name=f"oiu-worker-{udid[-6:]}")
        self._thread.start()

    def _spawn(self):
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        child_fd = child_sock.fileno()
        try:
            command = self.command_factory(self.udid, child_fd)
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=None,
                pass_fds=(child_fd,),
                close_fds=True,
            )
        except BaseException:
            parent_sock.close()
            child_sock.close()
            raise
        child_sock.close()
        return process, Channel(parent_sock)

    def _supervise(self):
        while True:
            with self._lock:
                if self._closed:
                    return
            process = channel = None
            reason = "Worker exited"
            try:
                process, channel = self._spawn()
                with self._lock:
                    if self._closed:
                        # close() raced with _spawn().
                        self._close_process(process, channel)
                        return
                    self._process = process
                    self._channel = channel
                    self.label = "Not connected: Connecting to the iPhone over CoreDevice"
                    self._status = dict(self._status, error="Connecting to the iPhone over CoreDevice", connected=False)
                self._read_loop(channel)
            except Exception as error:
                reason = str(error) or type(error).__name__
            finally:
                with self._lock:
                    if self._channel is channel:
                        self._channel = None
                    if self._process is process:
                        self._process = None
                    closed = self._closed
                if process is not None or channel is not None:
                    code = self._close_process(process, channel)
                    if code not in (None, 0) and reason == "Worker exited":
                        reason = f"Worker exited with status {code}"
                self._fail_pending(
                    ValueError("Device removed or control closed") if closed else OSError(reason)
                )
            if closed:
                return
            with self._lock:
                self.label = f"Not connected: {reason}"
                self._status = dict(self._status, connected=False, hid_available=False, error=reason)
            deadline = time.monotonic() + self.RETRY_SECONDS
            while time.monotonic() < deadline:
                with self._lock:
                    if self._closed:
                        return
                time.sleep(0.05)

    def _read_loop(self, channel):
        while True:
            message, payload = channel.recv()
            if message is None:
                return
            kind = message.get("type")
            if kind == "frame":
                frame_id = message.get("frame_id") or str(uuid.uuid4())
                worker_at = message.get("requested")
                self._next_frame_id = frame_id
                try:
                    self.device.upload(payload)
                except ValueError:
                    return  # Device was removed.
                finally:
                    self._next_frame_id = None
                if isinstance(worker_at, (int, float)):
                    with self._lock:
                        self._frame_times.append((frame_id, float(worker_at), self.device.at))
            elif kind == "status":
                label = message.get("label")
                status = message.get("status")
                with self._lock:
                    if isinstance(label, str):
                        self.label = label
                    if isinstance(status, dict):
                        self._status = status
            elif kind == "reply":
                req_id = message.get("id")
                result = message.get("result")
                with self._lock:
                    entry = self._pending.pop(req_id, None)
                if entry is not None:
                    if isinstance(result, dict):
                        self._align_input_end(result)
                        entry["result"] = result
                    else:
                        entry["error"] = OSError("Malformed worker reply")
                    entry["event"].set()

    def _align_input_end(self, result):
        """Map worker monotonic inputEndedAt onto the parent's frame upload timestamps."""
        worker_ended = result.get("inputEndedAt")
        if not isinstance(worker_ended, (int, float)):
            return
        with self._lock:
            times = list(self._frame_times)
        pre = [parent_at for _, worker_at, parent_at in times if worker_at <= worker_ended]
        if pre:
            result["inputEndedAt"] = max(pre)
            return
        post = [parent_at for _, worker_at, parent_at in times if worker_at > worker_ended]
        if post:
            result["inputEndedAt"] = min(post) - 1e-6

    def _fail_pending(self, error):
        with self._lock:
            entries = list(self._pending.values())
            self._pending.clear()
        for entry in entries:
            entry["error"] = error
            entry["event"].set()

    def _close_process(self, process, channel):
        if channel is not None:
            with contextlib.suppress(OSError):
                channel.send({"type": "close"})
        if process is not None and process.poll() is None:
            try:
                process.wait(SHUTDOWN_WAIT_SECONDS)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    process.terminate()
                try:
                    process.wait(TERMINATE_WAIT_SECONDS)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        process.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(TERMINATE_WAIT_SECONDS)
        if channel is not None:
            channel.close()
        return process.returncode if process is not None else None

    def ingest(self, image):
        return {"frameID": self._next_frame_id or str(uuid.uuid4())}

    def _live_status(self):
        with self._lock:
            label = self.label
            status = dict(self._status)
        summary = self.device.summary()
        live = bool(summary["capture_active"])
        status["captureActive"] = live
        status["sharing_active"] = live
        return dict(ok=True, message=label, status=status)

    def _send_request(self, operation, arguments, timeout=REQUEST_TIMEOUT_SECONDS):
        req_id = uuid.uuid4().hex
        event = threading.Event()
        entry = {"event": event, "result": None, "error": None}
        with self._lock:
            if self._closed:
                raise ValueError("Device removed or control closed")
            channel = self._channel
            if channel is None:
                if operation == "stop_control":
                    return {"ok": True, "message": "Input canceled and released for this phone"}
                return dict(ok=False, code="actionFailed", message=self.label, inputSent=False)
            self._pending[req_id] = entry
        try:
            channel.send({"type": "request", "id": req_id, "operation": operation, "arguments": arguments})
        except OSError as error:
            with self._lock:
                self._pending.pop(req_id, None)
            if operation == "stop_control":
                return {"ok": True, "message": "Input canceled and released for this phone"}
            return dict(ok=False, code="actionFailed", message=str(error) or "Worker connection closed", inputSent=False)
        if not event.wait(timeout):
            with self._lock:
                self._pending.pop(req_id, None)
            if operation == "stop_control":
                return {"ok": True, "message": "Input canceled and released for this phone"}
            return dict(ok=False, code="actionFailed", message="CoreDevice worker request timed out", inputSent=operation != "get_ui_tree")
        if entry["error"] is not None:
            if operation == "stop_control":
                return {"ok": True, "message": "Input canceled and released for this phone"}
            raise entry["error"]
        return entry["result"]

    def request(self, operation, **args):
        with self._lock:
            if self._closed:
                raise ValueError("Device removed or control closed")
        if operation == "stop_control":
            return self.stop_capture()
        if operation == "get_device_status":
            return self._live_status()
        timeout = 100.0 if operation == "batch" else REQUEST_TIMEOUT_SECONDS
        try:
            return self._send_request(operation, args, timeout=timeout)
        except OSError as error:
            return dict(
                ok=False,
                code="actionFailed",
                message=str(error) or "CoreDevice worker unavailable",
                inputSent=operation != "get_ui_tree",
            )

    def stop_capture(self):
        return self._send_request("stop_control", {}, timeout=10.0)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            channel = self._channel
            process = self._process
        if channel is not None:
            with contextlib.suppress(OSError):
                channel.send({"type": "close"})
        self._fail_pending(ValueError("Device removed or control closed"))
        self._thread.join(SHUTDOWN_WAIT_SECONDS)
        if self._thread.is_alive():
            if process is None:
                with self._lock:
                    process = self._process
            if process is not None and process.poll() is None:
                with contextlib.suppress(OSError):
                    process.terminate()
                self._thread.join(TERMINATE_WAIT_SECONDS)
            if self._thread.is_alive() and process is not None and process.poll() is None:
                with contextlib.suppress(OSError):
                    process.kill()
                self._thread.join(TERMINATE_WAIT_SECONDS)

    def remove(self):
        self.close()


def _default_command(udid, child_fd):
    return [sys.executable, "-m", "oiu.worker", "--udid", udid, "--fd", str(child_fd)]


class _WorkerDevice:
    """Minimal Device shim inside a worker process: forwards uploaded JPEGs over the channel."""

    def __init__(self, udid, channel):
        self.udid = udid
        self.channel = channel
        self.lock = threading.RLock()
        self.jpeg = b""
        self.frame_id = None
        self.at = 0.0
        self.backend = None
        self.ready = threading.Event()

    def upload(self, jpeg):
        if len(jpeg) > MAX_FRAME or not jpeg.startswith(b"\xff\xd8\xff"):
            raise ValueError("Expected JPEG up to 4 MiB")
        self.ready.wait(5.0)
        if self.backend is None:
            raise ValueError("Worker backend not initialized")
        frame_id = str(uuid.uuid4())
        requested = self.backend.pending
        with self.lock:
            self.frame_id, self.jpeg, self.at = frame_id, jpeg, time.monotonic()
        # Send the frame BEFORE waking wait_frame() via ingest(), so the parent always receives
        # the post-input frame strictly before the action reply that references it.
        self.channel.send({"type": "frame", "frame_id": frame_id, "requested": requested}, payload=jpeg)
        self.backend.ingest(jpeg)
        return {"frameID": frame_id}


def run_worker(udid, fd, backend_factory=None):
    """Worker subprocess entry point owning one CoreDeviceBackend (and its isolated PyTCP stack)."""
    sock = socket.socket(fileno=fd)
    channel = Channel(sock)
    device = _WorkerDevice(udid, channel)
    if backend_factory is None:
        from .coredevice import CoreDeviceBackend
        backend_factory = CoreDeviceBackend
    backend = backend_factory(device, udid)
    device.backend = backend
    device.ready.set()
    stop_event = threading.Event()
    active_threads = []
    threads_lock = threading.Lock()

    def request_shutdown(*_):
        stop_event.set()
        with contextlib.suppress(OSError):
            channel.sock.shutdown(socket.SHUT_RDWR)

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, request_shutdown)

    def push_status():
        last = None
        while not stop_event.is_set():
            try:
                snapshot = backend.request("get_device_status")
            except ValueError:
                break
            current = (snapshot.get("message"), json.dumps(snapshot.get("status", {}), sort_keys=True))
            if current != last:
                last = current
                try:
                    channel.send({"type": "status", "label": snapshot.get("message"), "status": snapshot.get("status")})
                except OSError:
                    stop_event.set()
                    break
            stop_event.wait(STATUS_POLL_SECONDS)

    def run_request(req_id, operation, arguments):
        try:
            result = backend.request(operation, **arguments)
        except (OSError, ValueError) as error:
            result = dict(
                ok=False,
                code=getattr(error, "code", "actionFailed"),
                message=str(error),
                inputSent=operation != "get_ui_tree",
            )
        except Exception as error:
            result = dict(
                ok=False,
                code="actionFailed",
                message=str(error) or type(error).__name__,
                inputSent=operation != "get_ui_tree",
            )
        with contextlib.suppress(OSError):
            channel.send({"type": "reply", "id": req_id, "result": result})

    status_thread = threading.Thread(target=push_status, daemon=True, name="oiu-worker-status")
    status_thread.start()

    try:
        while not stop_event.is_set():
            try:
                message, _ = channel.recv()
            except (OSError, ValueError):
                break
            if message is None:
                break
            kind = message.get("type")
            if kind == "close":
                break
            if kind == "request":
                req_id = message.get("id")
                operation = message.get("operation")
                arguments = message.get("arguments")
                if not isinstance(req_id, str) or not isinstance(operation, str) or not isinstance(arguments, dict):
                    continue
                if operation == "stop_control":
                    # Run immediately on a dedicated thread so a blocked action can never delay cancel.
                    t = threading.Thread(target=run_request, args=(req_id, operation, {}), daemon=True)
                else:
                    t = threading.Thread(target=run_request, args=(req_id, operation, arguments), daemon=True)
                with threads_lock:
                    active_threads[:] = [th for th in active_threads if th.is_alive()]
                    active_threads.append(t)
                t.start()
    finally:
        stop_event.set()
        with contextlib.suppress(Exception):
            backend.stop_capture()
        backend.close()
        with threads_lock:
            pending_threads = list(active_threads)
        for t in pending_threads:
            t.join(2.0)
        status_thread.join(1.0)
        channel.close()


def main():
    parser = argparse.ArgumentParser(description="Open iPhone Use per-phone CoreDevice worker")
    parser.add_argument("--udid", required=True)
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args()
    run_worker(args.udid, args.fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
