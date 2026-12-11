"""教程版项目的单元测试：验证检索、图链路、引用溯源。"""
import unittest

from src.agent import build_graph
from src.bm25 import BM25Index, tokenize
from src.retrieval import format_context, hybrid_search, is_relevant, retrieve


class TestHybridRetrieval(unittest.TestCase):
    """教程 08/09 课：稠密 + BM25 稀疏两路召回 + 融合。"""

    def test_tokenize_chinese_bigram(self):
        tokens = tokenize("牙龈出血")
        self.assertIn("牙龈", tokens)
        self.assertIn("龈出", tokens)
        self.assertIn("出血", tokens)

    def test_bm25_hits_exact_keyword(self):
        index = BM25Index(["牙龈炎是牙龈的炎症", "智齿需要拔除", "根管治疗步骤"])
        scores = index.scores("牙龈炎")
        self.assertEqual(len(scores), 3)
        self.assertGreater(scores[0], scores[1], "含关键词的文档应排在前面")

    def test_hybrid_rrf_and_weighted_both_work(self):
        for mode in ("rrf", "weighted"):
            with self.subTest(mode=mode):
                results = hybrid_search("牙龈出血要紧吗", k=3, ranker_type=mode)
                self.assertTrue(results)
                self.assertTrue(any("牙周病" in d.metadata.get("source", "") for d, _ in results))

    def test_hybrid_rejects_irrelevant(self):
        self.assertFalse(is_relevant(hybrid_search("今天天气怎么样")))


class TestRetrieval(unittest.TestCase):
    def test_relevant_question_hits_correct_doc(self):
        results = retrieve("牙龈出血要紧吗")
        self.assertTrue(results, "应检索到结果")
        self.assertIn("牙周病", results[0][0].metadata.get("source", ""))

    def test_score_threshold_rejects_irrelevant(self):
        results = retrieve("今天天气怎么样")
        self.assertFalse(is_relevant(results), "无关问题应判为不相关")

    def test_context_has_citation_markers(self):
        results = retrieve("智齿一定要拔吗")
        context, sources = format_context(results)
        self.assertIn("[1]", context)
        self.assertTrue(sources)
        self.assertIn("source", sources[0])


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.graph = build_graph()

    def test_generate_branch(self):
        result = self.graph.invoke({"question": "根管治疗疼不疼"})
        self.assertEqual(result["stage"], "generate")
        self.assertTrue(result["answer"])
        self.assertTrue(result["sources"])

    def test_reject_branch(self):
        result = self.graph.invoke({"question": "吃什么水果减肥"})
        self.assertEqual(result["stage"], "reject")
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
