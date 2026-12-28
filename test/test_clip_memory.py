import unittest
from types import SimpleNamespace

from memory.long_term_memory import Character, Semantic
from memory.short_term_memory import ClipInfo, ShortTermMemory


class ClipMemoryTests(unittest.TestCase):
    def test_updating_one_memory_does_not_change_the_next(self):
        args = SimpleNamespace(generate_episodic=False, generate_semantic=False,
                               process_audio=False, process_video=False)
        first = ShortTermMemory(args)
        first.memories["episodic"] = []
        first.update_episodic("first clip")
        first.update_semantic(["first fact"])
        second = ShortTermMemory(args)
        self.assertEqual(second.clip_info.description, [])
        self.assertEqual(second.clip_info.knowledge, [])
        self.assertEqual(second.clip_info.global_id, [])

    def test_character_updates_are_local_to_one_node(self):
        graph = Semantic()
        graph.characters = {i: Character(i) for i in (1, 2)}
        graph.add_node(1, [{"embedding": [1, 0]}], "voice")
        self.assertEqual(graph.characters[2].features["voice"], [])
        self.assertIsNot(graph.characters[1].features["face"], graph.characters[2].features["face"])

    def test_explicit_lists_are_kept_even_if_empty(self):
        supplied = []
        clip = ClipInfo(faces=supplied)
        self.assertIs(clip.faces, supplied)
        self.assertIsNot(clip.voices, ClipInfo().voices)
