"""教程版项目的单元测试：验证检索、图链路、引用溯源。"""
import unittest

from src.agent import build_graph
from src.retrieval import format_context, is_relevant, retrieve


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
