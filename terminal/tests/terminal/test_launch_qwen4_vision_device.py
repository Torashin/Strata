"""#9816: `--vision cpu` reached nothing for Qwen4 (the engine chose the card and kept picture memory free)."""

from __future__ import annotations

import unittest

from strata_cli.launch import runner as R
from strata_cli.launch import settings as L
from strata_control import tune_knobs

STANDALONE = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "port": 8095,
              "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--max-ctx", "49152", "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata"]}
MAIN = {"exe": "component:strata/strata", "arch": "qwen4exp", "port": 8095, "args": ["--model", "C:/m/q.gguf", "--vision"],
        "vision": {"exe": "C:/e/strata-vision-hip.exe", "cpu_exe": "C:/e/strata-vision.exe", "mmproj": "C:/m/mmproj.gguf", "gpu": True, "max_tokens": 1024}}


def derive(base: dict, vision: str | None) -> dict:
    return R.derive_config(base, L.LaunchSettings(family="qwen4-35b-a3b", vision=vision), bool_flags=tune_knobs.BOOL_FLAGS)


class Qwen4VisionDevice(unittest.TestCase):
    def test_cpu_reaches_the_standalone_engine(self):
        args = derive(STANDALONE, "cpu")["args"]
        self.assertEqual(args[args.index("--vision-device") + 1], "cpu")

    def test_an_earlier_device_is_replaced_not_repeated(self):
        args = derive({**STANDALONE, "args": [*STANDALONE["args"], "--vision-device", "gpu"]}, "cpu")["args"]
        self.assertEqual(args.count("--vision-device"), 1)
        self.assertEqual(args[args.index("--vision-device") + 1], "cpu")

    def test_cpu_switches_a_strata_vision_section_to_the_cpu_reader(self):
        section = derive(MAIN, "cpu")["vision"]
        self.assertIs(section["gpu"], False)
        self.assertEqual(section["exe"], "C:/e/strata-vision.exe")
        self.assertNotIn("cpu_exe", section)

    def test_nothing_asked_changes_nothing(self):
        self.assertNotIn("--vision-device", derive(STANDALONE, None)["args"])
        self.assertIs(derive(MAIN, None)["vision"]["gpu"], True)


if __name__ == "__main__":
    unittest.main()
