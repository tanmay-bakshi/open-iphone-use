"""Tests for multi-display and iPhone Duo support (display selection, HID routing, rotation, AX)."""
import asyncio
import contextlib
import copy
import io
import time
import unittest
from unittest.mock import AsyncMock

from PIL import Image

from oiu.accessibility import Archive, AccessibilitySession, Tree, request_archive
from oiu.core import Device
from oiu.coredevice import (
    CoreDeviceBackend,
    DisplayChangedError,
    UNIT,
    jpeg,
    panel_to_ui,
    select_display,
    select_touch_service_id,
    ui_to_panel,
)


def duo_display_info(active_id=2, outer_rot='rot0', inner_rot='rot90', both_off=False):
    return {
        'backlightState': 'off' if both_off else 'activeOn',
        'displays': [
            {
                'displayId': 1,
                'deviceName': 'primary',
                'primary': True,
                'external': False,
                'type': {'integrated': {}},
                'active': False if both_off else active_id == 1,
                'backlightState': 'activeOn' if (not both_off and active_id == 1) else 'off',
                'uniqueId': '987-654-321',
                'currentOrientation': outer_rot,
                'bounds': [[0.0, 0.0], [1398.0, 2034.0]],
                'pointScale': 3,
            },
            {
                'displayId': 2,
                'deviceName': 'primary-1',
                'primary': False,
                'external': False,
                'type': {'integrated': {}},
                'active': False if both_off else active_id == 2,
                'backlightState': 'activeOn' if (not both_off and active_id == 2) else 'off',
                'uniqueId': '123-456-789',
                'currentOrientation': inner_rot,
                'bounds': [[0.0, 0.0], [2007.0, 2853.0]],
                'pointScale': 3,
            },
            {
                'displayId': 3,
                'deviceName': 'external-0',
                'primary': False,
                'external': True,
                'type': {'external': {}},
                'active': True,
                'backlightState': 'activeOn',
                'uniqueId': 'ext-999',
                'currentOrientation': 'rot0',
                'bounds': [[0.0, 0.0], [2560.0, 1440.0]],
                'pointScale': 1,
            },
        ],
    }


def duo_connected_services():
    return {
        'connectedServices': [
            {'_ServiceID': 257, 'Product': 'CoreDevice touchscreen(987-654-321)', 'displayUUID': '987-654-321'},
            {'_ServiceID': 258, 'Product': 'CoreDevice touchscreen(123-456-789)', 'displayUUID': '123-456-789'},
            {'_ServiceID': 512, 'Product': 'CoreDevice keyboard'},
        ]
    }


def make_jpeg(size=(9, 19)):
    buf = io.BytesIO()
    Image.new('RGB', size, 'white').save(buf, format='JPEG')
    return buf.getvalue()


JPEG = make_jpeg()


class DisplaySelectionTests(unittest.TestCase):
    def test_selects_active_integrated_display_and_ignores_external(self):
        inner = select_display(duo_display_info(active_id=2, inner_rot='rot90'))
        self.assertEqual(inner['display_id'], 2)
        self.assertEqual(inner['unique_id'], '123-456-789')
        self.assertEqual(inner['orientation'], 'rot90')
        self.assertEqual(inner['point_bounds'], (669.0, 951.0))

        outer = select_display(duo_display_info(active_id=1, outer_rot='rot0'))
        self.assertEqual(outer['display_id'], 1)
        self.assertEqual(outer['unique_id'], '987-654-321')
        self.assertEqual(outer['orientation'], 'rot0')
        self.assertEqual(outer['point_bounds'], (466.0, 678.0))

    def test_falls_back_to_primary_when_both_integrated_displays_off(self):
        chosen = select_display(duo_display_info(both_off=True))
        self.assertEqual(chosen['display_id'], 1)

    def test_handles_single_display_phone_with_active_none(self):
        air = {
            'displays': [{
                'displayId': 1,
                'deviceName': 'primary',
                'primary': True,
                'external': False,
                'active': None,
                'backlightState': 'activeOn',
                'uniqueId': None,
                'currentOrientation': 'rot0',
                'bounds': [[0.0, 0.0], [1260.0, 2736.0]],
                'pointScale': 3,
            }]
        }
        chosen = select_display(air)
        self.assertEqual(chosen['display_id'], 1)
        self.assertIsNone(chosen['unique_id'])
        self.assertEqual(chosen['point_bounds'], (420.0, 912.0))

    def test_matches_touch_service_id_by_display_uuid(self):
        services = duo_connected_services()
        self.assertEqual(select_touch_service_id(services, '987-654-321'), 257)
        self.assertEqual(select_touch_service_id(services, '123-456-789'), 258)
        self.assertEqual(select_touch_service_id(services, None), 257)
        self.assertEqual(select_touch_service_id(services, 'unknown'), 257)

    def test_accepts_xpc_int_subclasses(self):
        class FakeXpcUInt64(int):
            pass

        info = duo_display_info(active_id=2, inner_rot='rot90')
        for display in info['displays']:
            display['displayId'] = FakeXpcUInt64(display['displayId'])
            display['pointScale'] = FakeXpcUInt64(display['pointScale'])
        chosen = select_display(info)
        self.assertEqual(type(chosen['display_id']), int)
        self.assertEqual(chosen['display_id'], 2)

        services = duo_connected_services()
        for svc in services['connectedServices']:
            svc['_ServiceID'] = FakeXpcUInt64(svc['_ServiceID'])
        matched = select_touch_service_id(services, '123-456-789')
        self.assertEqual(type(matched), int)
        self.assertEqual(matched, 258)


class OrientationTests(unittest.TestCase):
    def test_round_trip_all_orientations(self):
        for orientation in ('rot0', 'rot90', 'rot180', 'rot270'):
            px, py = ui_to_panel(0.28, 0.71, orientation)
            rx, ry = panel_to_ui(px, py, orientation)
            self.assertAlmostEqual(rx, 0.28, places=6)
            self.assertAlmostEqual(ry, 0.71, places=6)

    def test_rot90_maps_upright_ui_to_panel_coordinates(self):
        self.assertEqual(ui_to_panel(0.28, 0.26, 'rot90'), (0.26, 0.72))
        self.assertEqual(ui_to_panel(0.94, 0.43, 'rot90'), (0.43, 1.0 - 0.94))

    def test_jpeg_rot90_rotates_clockwise(self):
        # 16x24 BGRA image with top-left 8x8 block red (0, 0, 255, 255), rest white.
        w, h = 16, 24
        bgra = bytearray([255, 255, 255, 255] * (w * h))
        for y in range(8):
            for x in range(8):
                idx = (y * w + x) * 4
                bgra[idx:idx + 4] = bytes([0, 0, 255, 255])
        rotated = jpeg(bgra=bytes(bgra), size=(w, h), orientation='rot90')
        with Image.open(io.BytesIO(rotated)) as image:
            self.assertEqual(image.size, (h, w))
            # Top-left block rotated 90° CW moves to top-right (20, 4); top-left (4, 4) is white.
            r, g, b = image.getpixel((20, 4))
            self.assertGreater(r, 200)
            self.assertLess(g, 50)
            self.assertGreater(image.getpixel((4, 4))[1], 200)


class RotatedBackendTests(unittest.TestCase):
    def test_rotated_pointer_swipe_tap_ref_and_release(self):
        class RotatedFakeConnection:
            hid_available = True
            transport = 'USB'
            display_id = 2
            orientation = 'rot90'
            touch_service_id = 258
            hid = object()

            def __init__(self):
                self.calls = []
                self.accessibility = type('AX', (), {
                    'checked_point': AsyncMock(return_value=(574 / 669, 187 / 951)),
                })()

            async def frames(self):
                while True:
                    await asyncio.sleep(0.01)
                    yield JPEG

            async def touch_service(self):
                return self.hid

            async def tap(self, x, y):
                self.calls.append(('tap', x, y))

            async def drag(self, *path):
                self.calls.append(('drag', *path))

            async def release(self, x, y):
                self.calls.append(('release', x, y))

        conn = RotatedFakeConnection()

        @contextlib.asynccontextmanager
        async def opener(_udid):
            yield conn

        device = Device('duo', 'Duo', '00008160-TEST')
        backend = CoreDeviceBackend(device, device.udid, opener=opener)
        device.backend = backend
        self.addCleanup(backend.close)
        deadline = time.monotonic() + 3
        while not device.summary()['capture_active'] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(device.summary()['control_status'], 'Connected over USB (display 2, rot90)')

        # UI tap at (0.25, 0.4) under rot90 -> panel (0.4, 0.75).
        res = device.action('pointer_tap', {'expectedFrameID': device.frame_id, 'x': 0.25, 'y': 0.4})
        self.assertTrue(res['ok'], res)
        self.assertEqual(conn.calls[-1], ('tap', round(0.4 * UNIT), round(0.75 * UNIT)))

        # Wait for post-input frame, then swipe up: UI (0.5, 0.7)->(0.5, 0.3) -> panel (0.7, 0.5)->(0.3, 0.5).
        deadline = time.monotonic() + 3
        while device.at <= device.last_input_completed_at and time.monotonic() < deadline:
            time.sleep(0.01)
        res = device.action('swipe', {'expectedFrameID': device.frame_id, 'profile': 'up'})
        self.assertTrue(res['ok'], res)
        self.assertEqual(conn.calls[-1][1:5], (round(0.7 * UNIT), round(0.5 * UNIT), round(0.3 * UNIT), round(0.5 * UNIT)))

        # tap_ref receives panel-space coordinates and must NOT rotate them again.
        res = device.action('tap_ref', {'ref': 'github'})
        self.assertTrue(res['ok'], res)
        expected_px = round((574 / 669) * UNIT)
        expected_py = round((187 / 951) * UNIT)
        self.assertEqual(conn.calls[-1], ('tap', expected_px, expected_py))

        # stop_control releases the same panel coordinate.
        device.action('stop_control', {})
        self.assertEqual(conn.calls[-1], ('release', expected_px, expected_py))

    def test_display_change_reconnects_immediately(self):
        attempts = []
        second_connected = asyncio.Event()

        @contextlib.asynccontextmanager
        async def switching_opener(_udid):
            n = len(attempts) + 1
            attempts.append(time.monotonic())

            class SwitchConn:
                hid_available = True
                transport = 'USB'
                display_id = 2 if n == 1 else 1
                orientation = 'rot90' if n == 1 else 'rot0'
                hid = None

                async def frames(self):
                    if n == 1:
                        await asyncio.sleep(0.01)
                        raise DisplayChangedError('Active display changed from 2 to 1')
                    second_connected.set()
                    while True:
                        await asyncio.sleep(0.01)
                        yield JPEG

            yield SwitchConn()

        device = Device('duo', 'Duo', '00008160-SW')
        backend = CoreDeviceBackend(device, device.udid, opener=switching_opener)
        backend.RETRY_SECONDS = 5.0
        device.backend = backend
        self.addCleanup(backend.close)
        deadline = time.monotonic() + 2.0
        while len(attempts) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreaterEqual(len(attempts), 2)
        self.assertLess(attempts[1] - attempts[0], 1.0)


class DuoAccessibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_archive_encodes_display_id_and_bounds(self):
        root = {'class': 'AXPTranslationObject', 'pid': 1, 'objectID': 1, 'isApplicationElement': True}
        child = {'class': 'AXPTranslationObject', 'pid': 1, 'objectID': 2, 'isApplicationElement': False}
        raw = request_archive(6, root, point=(574.0, 187.0), display_id=2)
        decoded = Archive(raw).root
        self.assertEqual(decoded['parameters']['displayId'], 2)

        attrs = {
            21: {'class': 'NSValue', 'NS.rectval': '{{542, 155}, {86, 64}}', 'NS.special': 3},
            1: {'class': 'NSValue', 'NS.pointval': '{574, 187}', 'NS.special': 1},
            27: 1, 32: True, 33: 'GitHub', 45: 2, 53: '', 77: 1, 124: True,
            60: {'TokenType': 'AXElementTokenSimulator', 'ElementData': b'github-icon'},
        }
        root_attrs = {21: {'class': 'NSValue', 'NS.rectval': '{{0, 0}, {466, 678}}', 'NS.special': 3}, 8: [child], 9: [child]}
        t = Tree((1, 1), {(1, 1): root, (1, 2): child}, {(1, 1): root_attrs, (1, 2): {**attrs, 8: [], 9: []}},
                 {(1, 1): (), (1, 2): (0,)}, (), 4)
        ax = AccessibilitySession(None, display_id=2, display_bounds=(669.0, 951.0))
        ax.tree = ax.observed = t
        ax.observed_at = time.monotonic()
        ax.refs = {'github': (1, 2)}
        seen_display_ids = []

        async def fake_request(kind, target, attribute=0, point=None):
            if kind == 6:
                seen_display_ids.append(ax.display_id)
                return {'class': 'AXPTranslationObject', 'pid': 1, 'objectID': 99, 'isApplicationElement': False}
            if target['objectID'] == 1:
                return root_attrs
            return copy.deepcopy(attrs)

        ax.request = fake_request
        px, py = await ax.checked_point('github')
        self.assertAlmostEqual(px, 574.0 / 669.0, places=6)
        self.assertAlmostEqual(py, 187.0 / 951.0, places=6)
        self.assertEqual(seen_display_ids, [2, 2])


if __name__ == '__main__':
    unittest.main()
