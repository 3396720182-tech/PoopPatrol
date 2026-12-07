import importlib.util, os, struct, tempfile, unittest
from pathlib import Path
src = Path(__file__).resolve().parents[1] / 'src'


def _mod(name, fname):
    spec = importlib.util.spec_from_file_location(name, src / fname)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


mt = _mod('mt', 'mouse_trigger.py')
gs = _mod('gs_stop', 'grasp_servo.py')

DEVICES = '''I: Bus=0003 Vendor=046d Product=c534 Version=0111
N: Name="Logitech USB Receiver"
H: Handlers=sysrq kbd leds event2
B: EV=120013

I: Bus=0003 Vendor=046d Product=c534 Version=0111
N: Name="Logitech USB Receiver Mouse"
H: Handlers=event3 mouse0
B: EV=17

I: Bus=0019 Vendor=0000 Product=0000 Version=0000
N: Name="gpio-keys"
H: Handlers=kbd event0
B: EV=3
'''


class Parse(unittest.TestCase):
    def test_only_mouse_handlers_picked(self):
        self.assertEqual(mt.find_mice(DEVICES), [('/dev/input/event3', 'Logitech USB Receiver Mouse')])

    def test_no_mouse(self):
        self.assertEqual(mt.find_mice(''), [])

    def test_decode_drops_partial_tail(self):
        b = struct.pack(mt.EVENT_FMT, 1, 2, 1, 0x111, 1) + struct.pack(mt.EVENT_FMT, 1, 3, 0, 0, 0)
        self.assertEqual(mt.decode(b + b'\x00' * 5), [(1, 0x111, 1), (0, 0, 0)])


class Buttons(unittest.TestCase):
    def setUp(self):
        self.t = mt.Trigger(cooldown=1.0)

    def test_right_press_starts_immediately_when_idle(self):
        self.assertEqual(self.t.on_event(mt.EV_KEY, mt.BTN_RIGHT, 1, False, 100.0), 'start')

    def test_release_and_autorepeat_ignored(self):
        self.assertIsNone(self.t.on_event(mt.EV_KEY, mt.BTN_RIGHT, 0, False, 100.0))
        self.assertIsNone(self.t.on_event(mt.EV_KEY, mt.BTN_RIGHT, 2, False, 100.0))

    def test_right_ignored_while_running(self):
        self.assertIsNone(self.t.on_event(mt.EV_KEY, mt.BTN_RIGHT, 1, True, 100.0))

    def test_left_stops_only_while_running(self):
        self.assertEqual(self.t.on_event(mt.EV_KEY, mt.BTN_LEFT, 1, True, 100.0), 'stop')
        self.assertIsNone(self.t.on_event(mt.EV_KEY, mt.BTN_LEFT, 1, False, 100.0))

    def test_cooldown_after_run(self):
        self.t.finished(100.0)
        self.assertIsNone(self.t.on_event(mt.EV_KEY, mt.BTN_RIGHT, 1, False, 100.5))
        self.assertEqual(self.t.on_event(mt.EV_KEY, mt.BTN_RIGHT, 1, False, 101.1), 'start')

    def test_mouse_motion_ignored(self):
        self.assertIsNone(self.t.on_event(2, 0, 5, False, 100.0))   # EV_REL


class FakeRobot(gs.Robot):
    def __init__(self):   # 不连硬件
        self.q = {"J1": -90.0, "J2": 270.0, "J3": 20.0}
        self.sets = []

    def guard(self):
        pass

    def tip(self, e=None):
        return (self.q["J1"], 0.3, -0.1)

    def cmd(self):
        return dict(self.q)

    def ik_rz(self, j1, r, z, ref):
        return {"J1": j1, "J2": 270.0 + r * 10, "J3": 20.0 + z * 10}

    def _set(self, tgt, vel):
        self.q.update(tgt); self.sets.append(dict(vel))


class Stop(unittest.TestCase):
    def setUp(self):
        gs.STOP.update(req=False, fired=False)

    def tearDown(self):
        gs.STOP.update(req=False, fired=False)

    def test_stop_point_fires_once(self):
        gs.stop_point()                      # 未喊停: 无事
        gs.request_stop()
        with self.assertRaises(gs.Abort):
            gs.stop_point()
        gs.stop_point()                      # 已抛过一次: 收回零位的动作不再被打断

    def test_track_decelerates_then_aborts(self):
        r = FakeRobot()
        n = {"i": 0}

        def vel():
            n["i"] += 1
            if n["i"] == 10:
                gs.request_stop()
            return (20.0, 0.0, 0.0, False)   # 一直要求 J1 20°/s, 不会自己结束
        with self.assertRaises(gs.Abort):
            r.track(vel, 10.0, "t")
        j1v = [s.get("J1", 0.0) for s in r.sets]
        peak = max(abs(v) for v in j1v)
        self.assertGreater(peak, 1.0)
        self.assertEqual(r.sets[-1], {})                       # 最后一帧速度为 0
        drops = [abs(j1v[i]) - abs(j1v[i + 1]) for i in range(len(j1v) - 2)]
        self.assertLess(max(drops), 0.5 * peak)               # 没有一帧急刹到 0

    def test_move_joints_refuses_after_stop_request(self):
        r = FakeRobot(); r.ws = None
        gs.request_stop()
        with self.assertRaises(gs.Abort):
            r.move_joints({"J1": -80.0}, 1.0)
        self.assertEqual(r.sets, [])


class Lock(unittest.TestCase):
    def test_second_holder_rejected(self):
        p = os.path.join(tempfile.mkdtemp(), 'arm.lock')
        a = gs.take_arm_lock(p)
        with self.assertRaises(gs.Abort):
            gs.take_arm_lock(p)
        a.close()
        gs.take_arm_lock(p).close()


if __name__ == '__main__':
    unittest.main()
