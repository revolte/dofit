"""Model licenses from the Hugging Face model card, shown before a download."""
import unittest
from unittest import mock

from dofit import hf, run


def card(license=None, tags=(), **more):
    return {"cardData": dict({"license": license} if license else {}, **more), "tags": list(tags)}


class ModelLicense(unittest.TestCase):
    def setUp(self):
        hf.model_license.cache_clear()

    def lic(self, data):
        hf.model_license.cache_clear()
        with mock.patch.object(hf, "_get_json", return_value=data):
            return hf.model_license("someone/model-GGUF")

    def test_open_license(self):
        self.assertEqual(self.lic(card("apache-2.0")),
                         ("apache-2.0", "https://huggingface.co/someone/model-GGUF", True))

    def test_licenses_with_terms_link_to_them(self):
        name, link, is_open = self.lic(card(tags=["gguf", "license:llama3.2"]))
        self.assertEqual((name, is_open), ("llama3.2", False))
        self.assertEqual(link, "https://www.llama.com/llama3_2/license/")
        self.assertEqual(self.lic(card("gemma"))[1], "https://ai.google.dev/gemma/terms")

    def test_other_license_uses_its_name_and_relative_link(self):
        name, link, is_open = self.lic(card("other", license_name="qwen-research",
                                            license_link="LICENSE"))
        self.assertEqual((name, is_open), ("qwen-research", False))
        self.assertEqual(link, "https://huggingface.co/someone/model-GGUF/blob/main/LICENSE")

    def test_offline_or_unstated(self):
        with mock.patch.object(hf, "_get_json", side_effect=OSError("offline")):
            self.assertEqual(hf.model_license("a/b")[0], None)
        hf.model_license.cache_clear()
        with mock.patch.object(hf, "_get_json", return_value=card()):
            self.assertIn("not stated", hf.license_line("a/b"))

    def test_line(self):
        with mock.patch.object(hf, "_get_json", return_value=card("mit")):
            self.assertEqual(hf.license_line("a/mit"), "license: mit")
        with mock.patch.object(hf, "_get_json", return_value=card("gemma")):
            self.assertIn("read https://ai.google.dev/gemma/terms", hf.license_line("a/gemma"))


class Notices(unittest.TestCase):
    def test_phone_hint_says_keep_the_screen_on(self):
        self.assertIn("screen on", run.PHONE_SCREEN)
        self.assertIn("screen on", run.ANDROID_KILLED)
        self.assertNotIn("keeps it running with the screen off", run.ANDROID_KILLED)


if __name__ == "__main__":
    unittest.main()
