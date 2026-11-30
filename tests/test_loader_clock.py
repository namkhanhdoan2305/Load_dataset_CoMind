"""Clock identity, unit conversion and timestamp consistency checks."""

import unittest

from comind_loader.clock import clock_id, graph_time_us, microseconds


class TimeContractTests(unittest.TestCase):
    def test_units_and_recording_scopes(self):
        self.assertEqual(microseconds(0.2), 200000)
        self.assertNotEqual(clock_id("a"), clock_id("b"))

    def test_invalid_times_fail(self):
        for value in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                microseconds(value)

    def test_mixed_clock_or_mixed_units_fail(self):
        for row in ({"time_s": 0.2, "time_us": 200, "clock_id": clock_id("a")},
                    {"time_s": 0.2, "time_us": 200000, "clock_id": clock_id("b")}):
            with self.assertRaises(ValueError):
                graph_time_us(row, "a")

    def test_valid_clock_preserves_time(self):
        self.assertEqual(graph_time_us({"time_s": 0.2, "time_us": 200000,
                                        "clock_id": clock_id("a")}, "a"), 200000)


if __name__ == "__main__":
    unittest.main()
