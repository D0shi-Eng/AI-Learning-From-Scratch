import unittest

from labs.rag import BM25, QUESTIONS, chunk, course_chunks, load_lessons, score_rankings, words


class RagTest(unittest.TestCase):
    def test_words_lowercase_and_split(self):
        self.assertEqual(words("Q-Learning, 2 ways!"), ["q", "learning", "2", "ways"])

    def test_chunks_overlap_and_cover_everything(self):
        text = " ".join(str(i) for i in range(450))
        parts = chunk(text, size=200, overlap=50)
        self.assertEqual(parts[1].split()[0], "150")
        self.assertEqual(parts[-1].split()[-1], "449")

    def test_rare_word_wins_and_length_is_not_rewarded(self):
        index = BM25(["the cat sat", "the dog sat", "the " * 50 + "cat"])
        self.assertEqual(index.search("cat", 1)[0][0], 0)
        self.assertEqual(index.search("dog", 3)[0][0], 1)

    def test_loads_written_lessons_only(self):
        lessons = load_lessons(skip={"15-reinforcement-learning"})
        self.assertGreater(len(lessons), 100)
        self.assertFalse(any(key.startswith("15-") or key.endswith("README") for key, _, _ in lessons))

    def test_course_chunks_are_prose_from_earlier_modules(self):
        pieces = course_chunks(before="05")
        self.assertTrue(pieces and all(key < "05" and "`" * 3 not in text for key, text in pieces))

    def test_score_rankings_counts_positions_once_per_lesson(self):
        questions = [("q1", "a"), ("q2", "b")]
        ranks = {"q1": ["a", "a", "x"], "q2": ["x", "x", "b"]}
        self.assertEqual(score_rankings(ranks.get, questions), {"hit@1": 0.5, "hit@5": 1.0, "MRR": 0.75})

    def test_every_question_points_to_a_written_lesson(self):
        keys = {key for key, _, _ in load_lessons()}
        self.assertTrue(all(wanted in keys for _, wanted in QUESTIONS))


if __name__ == "__main__":
    unittest.main()
