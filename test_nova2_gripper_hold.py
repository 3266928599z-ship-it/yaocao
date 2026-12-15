from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from nova2_gripper import FAULT, FORCE, POSITION, SPEED, Gripper, GripperCalibrationError


class HoldTests(TestCase):
    def run_hold(self, *, opening, actual, duration, contact=False, stalled=False, short_of_limit=False,
                 open_limit=260):
        gripper = Gripper(None, 0, None)
        clock = 0.
        commands = []
        registers = {FAULT: 0}

        def status():
            if not commands:
                return (1, 1, actual)
            if contact:
                return (1, 2, actual)
            if stalled:
                return (1, 0, actual)
            if short_of_limit and commands[-1] == 260:
                return (1, 1, 259)
            return (1, 1, commands[-1])

        def write(reg, value):
            registers[reg] = value
            if reg == POSITION:
                self.assertLessEqual(abs(value - status()[2]), 15)
                commands.append(value)

        def sleep(seconds):
            nonlocal clock
            clock += seconds

        gripper.ready_arm = lambda: None
        gripper.idle_state = status
        gripper.status = status
        gripper.limits = lambda: (0, open_limit)
        gripper.read = registers.__getitem__
        gripper._set_register = write
        with patch("nova2_gripper.time.monotonic", side_effect=lambda: clock), patch(
            "nova2_gripper.time.sleep", side_effect=sleep
        ):
            if stalled:
                with self.assertRaisesRegex(ValueError, "步进完成"):
                    gripper.move_while_held(opening=opening, still_active=lambda: clock < duration)
            else:
                gripper.move_while_held(opening=opening, still_active=lambda: clock < duration)
        if commands:
            self.assertEqual((registers[FORCE], registers[SPEED]), (20, 30))
        return commands

    def test_uninitialized_gripper_rejects_before_any_write(self):
        gripper = Gripper(None, 0, None)
        gripper.ready_arm = Mock()
        gripper.limits = Mock(return_value=(0, 1000))
        gripper.status = Mock(return_value=(0, 1, 1000))
        gripper._set_register = Mock()
        with self.assertRaisesRegex(GripperCalibrationError, "尚未初始化"):
            gripper.move_while_held(opening=False, still_active=lambda: True)
        gripper._set_register.assert_not_called()

    def test_one_second_moves_half_of_short_stroke(self):
        commands = self.run_hold(opening=False, actual=260, duration=.999)
        self.assertEqual(len(commands), 20)
        self.assertEqual(commands[-1], 130)

    def test_full_stroke_respects_the_step_limit_in_both_directions(self):
        self.assertEqual(self.run_hold(opening=True, actual=0, duration=.999, open_limit=1000),
                         list(range(15, 301, 15)))
        self.assertEqual(self.run_hold(opening=False, actual=1000, duration=.999, open_limit=1000),
                         list(range(985, 699, -15)))

    def test_release_does_not_issue_more_steps(self):
        self.assertEqual(self.run_hold(opening=True, actual=130, duration=.05), [136])
        self.assertEqual(self.run_hold(opening=True, actual=130, duration=0), [])

    def test_open_stops_at_calibrated_limit(self):
        self.assertEqual(self.run_hold(opening=True, actual=255, duration=2), [260])
        self.assertEqual(self.run_hold(opening=True, actual=260, duration=2), [])
        self.assertEqual(self.run_hold(opening=False, actual=5, duration=2), [0])

    def test_endpoint_within_feedback_tolerance_is_not_commanded_again(self):
        self.assertEqual(self.run_hold(opening=True, actual=255, duration=2,
                                       short_of_limit=True), [260])

    def test_contact_stops_closing(self):
        self.assertEqual(self.run_hold(opening=False, actual=130, duration=2, contact=True), [124])

    def test_stalled_feedback_does_not_queue_more_moves(self):
        self.assertEqual(self.run_hold(opening=False, actual=130, duration=.05, stalled=True), [124])

    def test_calibration_limits_each_step_and_saves_verified_feedback(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "reference.json"
            gripper = Gripper(None, 0, path)
            registers = {FAULT: 0, 0x0402: 0, POSITION: 900}
            measured = 900

            def status():
                return (1, 1, measured)

            def write(address, value):
                nonlocal measured
                self.assertFalse(path.exists())
                registers[address] = value
                if address == POSITION:
                    self.assertEqual(value, 1000)
                    measured = value

            gripper.ready_arm = lambda: None
            gripper.idle_state = gripper.status = status
            gripper.read = registers.__getitem__
            gripper._set_register = write
            with (patch("builtins.input", side_effect=["1001", "1000", "", "1000", "OPEN", "SAVE", "SAVE"]),
                  patch("builtins.print")):
                gripper.calibrate_opening(0)
            self.assertEqual(gripper.limits(), (0, 1000))
