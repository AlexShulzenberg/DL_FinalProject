"""Run from the parent directory with python -m unittest app.test_chat."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import chat_store as history, rag


class ChatTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = patch.object(history, "DB", Path(tmp.name) / "test.sqlite3")
        db.start()
        self.addCleanup(db.stop)
        history.initialize()
        self.active = history.chats()[0]["id"]
        self.target = history.save_title("Machine Age")
        self.docs = {"other.pdf": ["Private document"]}

    def send(self, prompt):
        history.respond(self.active, prompt, self.docs, 4, .65, 120, .10, True)
        return history.messages(self.active)[-1]

    def test_isolation_and_deletion(self):
        history.add(self.active, "user", "Private question")
        history.add(history.save_title("Other"), "assistant", "Private answer")
        mid = history.add(self.target, "assistant", "Andromeda 3.12")
        with patch.object(rag, "build_index", side_effect=lambda chunks: chunks), \
             patch.object(rag, "search", side_effect=lambda q, chunks, k, w:
                          [(c, .9, .9, .9) for c in chunks]):
            row = self.send('@"machine age" Which update?')
        evidence = json.loads(row["evidence"])
        self.assertEqual(len(evidence), 1)
        source = evidence[0][0]
        self.assertEqual(history.preview(source), "Andromeda 3.12")
        history.remove(self.target, mid)
        self.assertEqual(history.preview(source), "Message deleted.")
        history.initialize()
        self.assertEqual(len(history.messages(self.active)), 3)
        history.remove(self.active, row["id"])
        self.assertEqual(history.messages(self.active)[-1]["role"], "user")

    def test_no_fallback(self):
        with patch.object(rag, "build_index") as build:
            for prompt in ('@"New chat" test', '@missing test', '#"Machine Age" test',
                           '@missing', '@a @b test'):
                self.assertEqual(self.send(prompt)["kind"], "error")
            build.assert_not_called()

    def test_titles(self):
        history.save_title("Планы", self.target)
        self.assertEqual(history.route("#планы вопрос")[0]["id"], self.target)
        with self.assertRaises(ValueError):
            history.save_title("ПЛАНЫ")
        history.remove(self.target)
        with self.assertRaises(ValueError):
            history.route("@Планы вопрос")

    def test_grouped_sources(self):
        hits = [(rag.Chunk("guide", 1, i, "text"), .8, .9, .4) for i in range(1, 5)]
        msg, cited, other = history.grouped_sources("A [guide, p. 1, #3] B [guide, p. 1, #3]", hits)
        self.assertEqual(cited, [hits[2]])
        self.assertEqual(len(other), 3)
        self.assertEqual(msg.count("[1] guide"), 2)
        self.assertFalse(history.grouped_sources("No answer", hits)[1])

    def test_compact_references(self):
        hits = [(rag.Chunk("guide", 1, i, "text"), .8, .9, .4) for i in range(1, 5)]
        msg, cited, other = history.grouped_sources(
            "A [guide, p. 1, #3] B [guide, p. 1, #3]", hits, compact=True)
        self.assertEqual((msg, len(cited), len(other)), ("A [1] B [1]", 1, 3))

