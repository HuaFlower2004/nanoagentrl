"""
Nested arithmetic with a calculator that does one operation per call.

    python nanoagentrl.py --env calculator:Calculator --steps 60

A 0.6B model cannot compute ((17 * 44) - 93) * 31 in its head. Before training it often sends all
calls at once, without waiting for the results that the later ones need, or it stops after the first
call. The test split has other expressions of the same kind.
"""

import random
import re

from nanoagentrl import Env, tool


class Calculator(Env):
    """Nested arithmetic with a calculator that does one operation per call."""

    system = (
        "You compute the value of an arithmetic expression with a calculator that does one "
        "operation on two numbers per call. Call it once for every operation, in the right order, "
        "and use the results it returns in later calls. Then reply with the final number."
    )
    tools = [tool("calc", "Compute a op b. op is +, - or *.", a="number", op="string", b="number")]

    def __init__(self, seed: int, split: str = "train") -> None:
        rng = random.Random(f"calculator/{split}/{seed}")
        value = rng.randint(11, 99)
        text = str(value)
        for i in range(rng.randint(1, 4)):
            op, n = rng.choice("+-*"), rng.randint(11, 99)
            text = f"({text})" if i else text
            if rng.random() < 0.5:
                text, value = f"{text} {op} {n}", self.compute(value, op, n)
            else:
                text, value = f"{n} {op} {text}", self.compute(n, op, value)
        self.question, self.gold = f"What is {text}?", value

    @staticmethod
    def compute(a: float, op: str, b: float) -> float:
        return {"+": a + b, "-": a - b, "*": a * b}[op]

    def call(self, name: str, args: dict) -> str:
        return f"{self.compute(float(args['a']), args['op'], float(args['b'])):.12g}"

    def score(self, answer: str) -> float:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        return float(bool(numbers) and float(numbers[-1]) == self.gold)
