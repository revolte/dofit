import unittest
from unittest import mock
from urllib.parse import parse_qs, urlparse

from dofit import gui, hardware


def fake_hw():
    hw = hardware.manual(16, 8)
    hw.gpus[0].name = "RTX 4060"
    return hw


class Feedback(unittest.TestCase):
    def test_summary_has_machine_and_no_paths(self):
        with mock.patch.object(hardware, "cpu_name", return_value="Ryzen 7"):
            s = gui.machine_summary(fake_hw())
        for part in ("Dofit " + gui.__version__, "16 GB RAM", "RTX 4060 8 GB", "Ryzen 7", "Python "):
            self.assertIn(part, s)
        self.assertNotIn("/home", s)

    def test_summary_survives_a_failing_detection(self):
        with mock.patch.object(hardware, "detect", side_effect=OSError("no")):
            self.assertTrue(gui.machine_summary().startswith("Dofit "))

    def test_problem_form_is_prefilled(self):
        with mock.patch.object(hardware, "cpu_name", return_value=""):
            url = gui.feedback_url("problem", fake_hw())
        q = parse_qs(urlparse(url).query)
        self.assertTrue(url.startswith(gui.HOMEPAGE + "/issues/new?"))
        self.assertEqual(q["template"], ["bug.yml"])
        self.assertIn("RTX 4060", q["machine"][0])

    def test_idea_and_talk(self):
        self.assertIn("template=idea.yml", gui.feedback_url("idea"))
        self.assertEqual(gui.feedback_url("talk"), gui.HOMEPAGE + "/discussions")
