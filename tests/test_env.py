"""The environment interface and the calculator."""

import pytest

import nanoagentrl as nano
from calculator import Calculator


def call(text):
    return f"<tool_call>\n{text}\n</tool_call>"


def test_tasks_depend_only_on_seed_and_split():
    a = [(e.question, e.gold) for e in map(Calculator, range(50))]
    b = [(e.question, e.gold) for e in map(Calculator, range(50))]
    test = [Calculator(s, "test").question for s in range(50)]
    assert a == b
    assert len(set(a)) > 45
    assert not {q for q, _ in a} & set(test)


def test_calculator_gold_is_the_value_of_the_expression():
    for seed in range(300):
        env = Calculator(seed)
        assert eval(env.question.removeprefix("What is ").removesuffix("?")) == env.gold


def test_a_whole_calculator_episode():
    env = Calculator(0)
    env.question, env.gold = "What is (12 + 30) * 2?", 84
    assert env.step(call('{"name": "calc", "arguments": {"a": 12, "op": "+", "b": 30}}')) == (
        ["42"],
        0.0,
    )
    assert env.step(call('{"name": "calc", "arguments": {"a": 42, "op": "*", "b": 2}}')) == (
        ["84"],
        0.0,
    )
    assert env.step("The result is 84.") == ([], 1.0)


@pytest.mark.parametrize(
    ("answer", "reward"),
    [
        ("84", 1),
        ("(12+30)*2 = 84", 1),
        ("84.0", 1),
        ("1,084", 0),
        ("84 or 85", 0),
        ("", 0),
        ("no idea", 0),
        ("-84", 0),
    ],
)
def test_calculator_scores_the_last_number(answer, reward):
    env = Calculator(0)
    env.gold = 84
    assert env.score(answer) == reward


def test_large_results_are_not_rounded():
    env = Calculator(0)
    assert env.call("calc", {"a": 123456789, "op": "+", "b": 1}) == "123456790"


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[1, 2]",
        '{"name": "calc"}',
        '{"name": "calc", "arguments": "12 + 30"}',
        '{"name": "shell", "arguments": {}}',
        '{"name": "calc", "arguments": {"a": "x", "op": "+", "b": 1}}',
        '{"name": "calc", "arguments": {"a": 1, "op": "/", "b": 1}}',
        '{"name": ["calc"], "arguments": {}}',
    ],
)
def test_mistakes_come_back_as_text(bad):
    (reply,), reward = Calculator(0).step(call(bad))
    assert reply.startswith("Error")
    assert "Traceback" not in reply
    assert reward == 0.0


def test_two_calls_in_one_turn_get_two_answers():
    one = '{"name": "calc", "arguments": {"a": 1, "op": "+", "b": 1}}'
    two = '{"name": "calc", "arguments": {"a": 5, "op": "-", "b": 7}}'
    assert Calculator(0).step(call(one) + call(two)) == (["2", "-2"], 0.0)


def test_thoughts_are_neither_calls_nor_answers():
    env = Calculator(0)
    one = '{"name": "calc", "arguments": {"a": 1, "op": "+", "b": 1}}'
    thought = f"<think>\nMaybe {call(one)} or {env.gold + 1}?\n</think>\n\n"
    assert env.step(thought + str(env.gold)) == ([], 1.0)
    assert env.step(thought + call(one)) == (["2"], 0.0)


def test_a_tool_parameter_may_be_called_name():
    schema = nano.tool("person", "Look up a person.", name="string", description="string")
    assert list(schema["function"]["parameters"]["properties"]) == ["name", "description"]
    assert schema["function"]["name"] == "person"


def test_load_env():
    assert nano.load_env("calculator:Calculator") is Calculator
    assert nano.load_env("sql_env:SQL").__name__ == "SQL"


@pytest.mark.parametrize("name", ["calculator", "calculator:Nope", "calculator:tool"])
def test_a_wrong_env_name_says_what_is_expected(name):
    with pytest.raises(ValueError, match="module:Class"):
        nano.load_env(name)
