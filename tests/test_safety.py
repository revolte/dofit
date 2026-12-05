import unittest
from unittest import mock

from dofit import engines


class Cors(unittest.TestCase):
    def test_restricts_origins_when_the_server_knows_the_option(self):
        with mock.patch.object(engines, "server_help", return_value="--cors-origins ORIGINS ..."):
            self.assertEqual(engines.safety_args("srv"), ["--cors-origins", "localhost"])
            # the user's own choice wins: dofit run MODEL -- --cors-origins '*'
            self.assertEqual(engines.safety_args("srv", ["--cors-origins", "*"]), [])

    def test_older_servers_get_nothing_they_would_refuse(self):
        with mock.patch.object(engines, "server_help", return_value="-m FILE  --port PORT"):
            self.assertEqual(engines.safety_args("srv"), [])


if __name__ == "__main__":
    unittest.main()


class Names(unittest.TestCase):
    def test_file_name_wins_over_the_name_inside(self):
        from dofit.planner import model_name
        self.assertEqual(model_name("/m/Qwen3-4B-Q4_K_M.gguf", "Qwen3 4B Instruct Awq"), "Qwen3-4B-Q4_K_M")
        self.assertEqual(model_name("Q4/big-00001-of-00003.gguf"), "big")
        self.assertEqual(model_name("C:\\Users\\x\\models\\m-Q8_0.gguf"), "m-Q8_0")
        blob = "/b/sha256-" + "9465e63a" * 8
        self.assertEqual(model_name(blob, "Qwen3 0.6B"), "Qwen3 0.6B")   # Ollama blobs
