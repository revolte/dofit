"""The window raises the context by itself when a local model runs out of room."""
import os
import tempfile
import unittest
from unittest import mock

from dofit import cloud, codecheck as cc
from dofit.gui import context_args, next_context


class Pieces(unittest.TestCase):
    def test_next_context(self):
        self.assertEqual(next_context(8192), 16384)
        self.assertEqual(next_context(16384), 32768)
        self.assertEqual(next_context(5000), 8192)
        self.assertIsNone(next_context(32768))          # larger only by hand

    def test_context_args(self):
        self.assertEqual(context_args("auto"), [])
        self.assertEqual(context_args("auto", 16384), ["--ctx", "16384"])
        self.assertEqual(context_args(" 8192 ", 16384), ["--ctx", "8192"])   # the user's choice wins

    def test_context_errors(self):
        self.assertTrue(cloud.is_context_error("the request exceeds the available context size, try increasing it"))
        self.assertFalse(cloud.is_context_error("cannot reach 127.0.0.1:8080"))
        self.assertFalse(cloud.is_context_error(None))

    def test_finish_reason_is_reported(self):
        class Resp(list):
            def close(self): pass
        resp = Resp([b'data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}\n',
                     b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n', b"data: [DONE]\n"])
        info = {}
        with mock.patch.object(cloud, "_request", return_value=resp):
            out = list(cloud.stream_chat("openai", "http://127.0.0.1:8080/v1", "", "m", [], info=info))
        self.assertEqual(out, [("think", "hmm")])
        self.assertEqual(info["finish"], "length")

    def test_codecheck_refused_request_means_no_room(self):
        def chat(m):
            raise cloud.CloudError("the request exceeds the available context size")
        rep = cc.solve("add", chat, ask=lambda: True, log=lambda *a: None)
        self.assertEqual((rep["ok"], rep["note"], rep["tries"]), (False, cc.NO_ROOM, 1))


@unittest.skipUnless(os.environ.get("DISPLAY") or os.name == "nt", "needs a display")
class Window(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from dofit import gui
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = mock.patch.object(cloud, "CONFIG_PATH", os.path.join(d.name, "gui.json"))
        p.start()
        self.addCleanup(p.stop)
        self.root = tk.Tk()
        self.addCleanup(self.root.destroy)
        self.app = gui.App(self.root)
        self.app.server = mock.Mock(running=lambda: True)
        self.app.ready_port, self.app.running_ctx = 8080, 8192
        self.app.running_spec = "model.gguf"
        self.app.is_local = lambda: True
        self.app._clear_chat()                      # a chat is going on, no welcome text

    def test_full_context_restarts_bigger_and_asks_again(self):
        app = self.app
        app.history = [{"role": "user", "content": "long question"}]
        with mock.patch.object(app, "start") as start, mock.patch.object(app, "send") as send:
            app.answering = True
            app._answer_done("", None, {"finish": "length"}, "long question")
            start.assert_called_once_with(ask=False)
            self.assertEqual(app.ctx_var.get(), "auto")          # the menu keeps the user's choice
            self.assertEqual(app._ctx_args("model.gguf"), ["--ctx", "16384"])
            self.assertEqual(app._ctx_args("other.gguf"), [])     # another model starts at auto
            self.assertEqual(app.history, [])
            app.model_ready()                           # the restarted model is ready
            send.assert_called_once()
        self.assertEqual(app.message_text(), "long question")
        self.assertIn("Restarting it with 16384", app.chat.get("1.0", "end"))

    def test_normal_end_does_not_restart(self):
        app = self.app
        app.history = [{"role": "user", "content": "hi"}]
        with mock.patch.object(app, "start") as start:
            app._answer_done("hello", None, {"finish": "stop"}, "hi")
            start.assert_not_called()
        self.assertEqual(len(app.history), 2)

    def test_a_context_the_user_chose_is_kept(self):
        app = self.app
        app.ctx_var.set("8192")
        app.history = [{"role": "user", "content": "x"}]
        with mock.patch.object(app, "start") as start:
            app._answer_done("", None, {"finish": "length"}, "x")
            start.assert_not_called()
        self.assertEqual(app.ctx_var.get(), "8192")
        self.assertIn("Choose a larger", app.chat.get("1.0", "end"))

    def test_at_the_limit_it_explains(self):
        app = self.app
        app.running_ctx = 32768
        app.history = [{"role": "user", "content": "x"}]
        with mock.patch.object(app, "start") as start:
            app._answer_done("", "the request exceeds the available context size", {}, "x")
            start.assert_not_called()
        self.assertIn("Choose a larger", app.chat.get("1.0", "end"))


if __name__ == "__main__":
    unittest.main()
