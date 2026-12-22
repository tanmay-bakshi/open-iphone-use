"""Tests for per-phone worker subprocess isolation (oiu.worker)."""
import os
import sys
import tempfile
import threading
import time
import unittest

from oiu import coredevice
from oiu.core import Device, Registry
from oiu.worker import WorkerBackend

# Helper script executed inside real child worker processes.
FAKE_WORKER_SCRIPT = r"""
import asyncio
import contextlib
import io
import os
import sys
import threading

from PIL import Image
from oiu.accessibility import AXError
from oiu.coredevice import CoreDeviceBackend
from oiu.worker import run_worker

buf = io.BytesIO()
Image.new('RGB', (9, 19), 'white').save(buf, format='JPEG')
JPEG = buf.getvalue()

class FakeAX:
    def __init__(self, mode):
        self.mode = mode
    async def refresh(self):
        return {'ok': True, 'rows': f'r1|tap|button|PID{os.getpid()}|', 'count': 1}
    async def checked_point(self, ref):
        if self.mode == 'block':
            await asyncio.Event().wait()
        if ref == 'covered':
            raise AXError('targetCovered', 'covered')
        return (0.25, 0.2)

class FakeConnection:
    def __init__(self, mode):
        self.hid_available = True
        self.hid = object()
        self.transport = 'USB'
        self.max_bitrate = 6_000_000
        self.mode = mode
        self.accessibility = FakeAX(mode)
        self.frame_delay = 0.01
        self.calls = []
    async def frames(self):
        while True:
            await asyncio.sleep(self.frame_delay)
            yield JPEG
    async def touch_service(self):
        return self.hid
    async def tap(self, x, y):
        self.calls.append(('tap', x, y))
    async def drag(self, *path):
        self.calls.append(('drag', *path))
    async def press(self, keys):
        self.calls.append(('press', keys))
    async def button(self, page, code):
        self.calls.append(('button', page, code))
    async def release(self, x, y):
        self.calls.append(('release', x, y))

def factory(device, udid):
    mode = os.environ.get('OIU_TEST_MODE', 'normal')
    if mode == 'crash_once':
        flag = os.environ['OIU_TEST_CRASH_FLAG']
        if not os.path.exists(flag):
            open(flag, 'w').close()
            os._exit(42)
    conn = FakeConnection(mode)
    @contextlib.asynccontextmanager
    async def opener(_udid):
        if mode == 'block':
            conn.accessibility.mode = 'block'
        yield conn
    backend = CoreDeviceBackend(device, udid, opener=opener)
    return backend

udid = sys.argv[1]
fd = int(sys.argv[2])
run_worker(udid, fd, backend_factory=factory)
"""


def fake_command_factory(mode='normal', crash_flag=None):
    def build(udid, child_fd):
        return [sys.executable, '-c', FAKE_WORKER_SCRIPT, udid, str(child_fd)]
    return build


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


class WorkerIsolationTests(unittest.TestCase):
    def _make_device(self, name, udid, mode='normal', crash_flag=None):
        env_backup = {}
        os.environ['OIU_TEST_MODE'] = mode
        env_backup['OIU_TEST_MODE'] = mode
        if crash_flag is not None:
            os.environ['OIU_TEST_CRASH_FLAG'] = crash_flag
        device = Device(name, name, udid)
        backend = WorkerBackend(device, udid, command_factory=fake_command_factory(mode, crash_flag))
        backend.RETRY_SECONDS = 0.1
        device.backend = backend
        self.addCleanup(backend.close)
        return device, backend

    def tearDown(self):
        os.environ.pop('OIU_TEST_MODE', None)
        os.environ.pop('OIU_TEST_CRASH_FLAG', None)

    def test_usb_lock_removed_from_coredevice(self):
        self.assertFalse(hasattr(coredevice, '_usb_tunnel'))
        self.assertFalse(hasattr(coredevice, 'USB_BUSY'))

    def test_two_usb_workers_run_simultaneously_in_separate_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = Registry(directory)
            registry.backend_factory = lambda d: WorkerBackend(d, d.udid, command_factory=fake_command_factory('normal'))
            self.addCleanup(registry.close)
            a = registry.create('00008110-AAAA', 'Phone A')
            b = registry.create('00008110-BBBB', 'Phone B')
            self.assertTrue(wait_until(lambda: a.summary()['capture_active'] and b.summary()['capture_active']))
            self.assertEqual(a.summary()['control_status'], 'Connected over USB')
            self.assertEqual(b.summary()['control_status'], 'Connected over USB')
            pid_a = a.backend._process.pid
            pid_b = b.backend._process.pid
            self.assertNotEqual(pid_a, pid_b)
            self.assertNotEqual(pid_a, os.getpid())
            # Each worker reports its own distinct PID via get_ui_tree.
            tree_a = a.action('get_ui_tree', {})
            tree_b = b.action('get_ui_tree', {})
            self.assertIn(f'PID{pid_a}', tree_a['rows'])
            self.assertIn(f'PID{pid_b}', tree_b['rows'])
            # Pre-input frame is rejected; returned frame is accepted immediately.
            old_frame = a.frame_id
            tap_a = a.action('pointer_tap', {'expectedFrameID': old_frame, 'x': 0.5, 'y': 0.5})
            self.assertTrue(tap_a['ok'], tap_a)
            self.assertEqual(tap_a['frame']['frameID'], a.frame_id)
            with self.assertRaisesRegex(ValueError, 'before your last action'):
                a.action('pointer_tap', {'expectedFrameID': old_frame, 'x': 0.5, 'y': 0.5})
            tap_next = a.action('pointer_tap', {'expectedFrameID': tap_a['frame']['frameID'], 'x': 0.25, 'y': 0.75})
            self.assertTrue(tap_next['ok'], tap_next)
            # AXError code propagates intact across the worker boundary.
            rejected = a.action('tap_ref', {'ref': 'covered'})
            self.assertFalse(rejected['ok'])
            self.assertEqual(rejected['code'], 'targetCovered')
            self.assertFalse(rejected['inputSent'])
            # Removing one phone stops only its worker.
            registry.remove(a.id)
            self.assertTrue(wait_until(lambda: b.summary()['capture_active']))
            self.assertTrue(b.action('pointer_tap', {'expectedFrameID': b.frame_id, 'x': 0.5, 'y': 0.5})['ok'])
            registry.remove(b.id)
            self.assertIsNone(a.backend._process)
            self.assertIsNone(b.backend._process)

    def test_stop_control_and_status_bypass_blocked_action(self):
        device, backend = self._make_device('blocked', '00008110-BLCK', mode='block')
        self.assertTrue(wait_until(lambda: device.summary()['capture_active']))
        result = {}
        runner = threading.Thread(target=lambda: result.update(device.action('batch', {
            'steps': [{'operation': 'tap_ref', 'ref': 'r1'}, {'operation': 'send_key', 'key': 'home'}]
        })))
        runner.start()
        time.sleep(0.15)
        # Status must reply immediately without waiting for the blocked batch.
        t0 = time.monotonic()
        status = backend.request('get_device_status')
        self.assertTrue(status['ok'])
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertTrue(status['status']['captureActive'])
        # Stop must cancel the blocked batch inside the worker promptly.
        device.action('stop_control', {})
        runner.join(4.0)
        self.assertFalse(runner.is_alive())
        self.assertFalse(result['ok'])

    def test_worker_restarts_after_unexpected_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            flag = os.path.join(directory, 'crashed')
            device, backend = self._make_device('crash', '00008110-CRSH', mode='crash_once', crash_flag=flag)
            self.assertTrue(wait_until(lambda: os.path.exists(flag) and device.summary()['capture_active'], timeout=8.0))
            self.assertEqual(device.summary()['control_status'], 'Connected over USB')


if __name__ == '__main__':
    unittest.main()
