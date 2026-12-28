import unittest

from labs.toolkit import Tools, calculate, run_agent


def make_tools():
    tools = Tools()

    @tools.register
    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b

    return tools


class ToolkitTest(unittest.TestCase):
    def test_schema_comes_from_the_signature(self):
        self.assertEqual(make_tools().schema(), [{"name": "add", "description": "Add two numbers.", "parameters": {"a": "float", "b": "float"}}])

    def test_call_validates_before_running(self):
        tools = make_tools()
        self.assertEqual(tools.call({"tool": "add", "args": {"a": 2, "b": 0.5}}), {"ok": True, "result": 2.5})
        self.assertIn("unknown tool", tools.call({"tool": "rm", "args": {}})["error"])
        self.assertIn("missing ['b']", tools.call({"tool": "add", "args": {"a": 1}})["error"])
        self.assertIn("must be float", tools.call({"tool": "add", "args": {"a": "1", "b": 2}})["error"])

    def test_calculator_refuses_code(self):
        self.assertEqual(calculate("2 * (3 + 4) - 1 / 2"), 13.5)
        for bad in ("__import__('os')", "9 ** 9 ** 9", "open('x')", "True + 1"):
            with self.assertRaises(ValueError):
                calculate(bad)

    def test_agent_stops_at_the_step_limit(self):
        answer, trace = run_agent(lambda task, trace: {"tool": "add", "args": {"a": 1, "b": 1}}, make_tools(), "loop", 3)
        self.assertIsNone(answer)
        self.assertEqual(len(trace), 3)


if __name__ == "__main__":
    unittest.main()
