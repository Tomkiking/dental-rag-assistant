"""多轮对话测试：会话记忆、追问改写、会话隔离、拒答。"""
import unittest

from langchain_core.messages import HumanMessage

from src.chat import build_chat_graph, clear_session, get_history, make_config


class TestMultiTurn(unittest.TestCase):
    def setUp(self):
        self.graph = build_chat_graph()

    def test_first_turn_no_rewrite(self):
        """第一轮没有历史，改写后的问题应等于原问题。"""
        config = make_config("test-first-turn")
        clear_session("test-first-turn")
        result = self.graph.invoke(
            {"messages": [HumanMessage(content="根管治疗疼不疼")]}, config=config
        )
        self.assertEqual(result["standalone"], "根管治疗疼不疼")
        self.assertEqual(result["stage"], "generate")

    def test_memory_accumulates(self):
        """同一会话两轮对话后，历史消息累积到 4 条。"""
        tid = "test-memory"
        clear_session(tid)
        config = make_config(tid)
        self.graph.invoke({"messages": [HumanMessage(content="根管治疗疼不疼")]}, config=config)
        result = self.graph.invoke(
            {"messages": [HumanMessage(content="那要花多少钱呢")]}, config=config
        )
        self.assertEqual(len(result["messages"]), 4)
        self.assertEqual(len(get_history(tid)), 4)

    def test_session_isolation(self):
        """不同 thread_id 的会话互不干扰。"""
        clear_session("test-thread-a")
        clear_session("test-thread-b")
        self.graph.invoke(
            {"messages": [HumanMessage(content="根管治疗疼不疼")]},
            config=make_config("test-thread-a"),
        )
        self.assertEqual(len(get_history("test-thread-a")), 2)
        self.assertEqual(len(get_history("test-thread-b")), 0)

    def test_clear_session(self):
        """清空后历史应为 0 条。"""
        tid = "test-clear"
        self.graph.invoke(
            {"messages": [HumanMessage(content="智齿一定要拔吗")]},
            config=make_config(tid),
        )
        self.assertGreater(len(get_history(tid)), 0)
        clear_session(tid)
        self.assertEqual(len(get_history(tid)), 0)

    def test_reject_branch(self):
        """无关问题走拒答分支。"""
        tid = "test-reject"
        clear_session(tid)
        result = self.graph.invoke(
            {"messages": [HumanMessage(content="今天天气怎么样")]},
            config=make_config(tid),
        )
        self.assertEqual(result["stage"], "reject")
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
