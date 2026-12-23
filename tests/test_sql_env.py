"""The SQL environment: correct answers, no leakage between splits, and a closed sandbox."""

import json
import re
import time
from pathlib import Path

import pytest

import sql_env
from sql_env import SQL


def ask(env, query):
    (reply,), _ = env.step(
        f"<tool_call>{json.dumps({'name': 'sql', 'arguments': {'query': query}})}</tool_call>"
    )
    return reply


@pytest.mark.parametrize("split", ["train", "test"])
def test_the_reference_query_finds_the_gold_answer(split):
    """The answer is computed in Python and the query runs in SQLite, so both would have to be wrong."""
    seen = set()
    for seed in range(400):
        env = SQL(seed, split)
        result = ask(env, env.query)
        assert env.score(result.splitlines()[-1]) == 1.0, (
            seed,
            env.question,
            env.query,
            result,
            env.gold,
        )
        seen.add(env.tag)
    assert seen == set(sql_env.QUESTIONS)


def test_tasks_depend_only_on_seed_and_split():
    def key(e):
        return e.question, e.gold, e.schema, e.things, e.events

    assert [key(SQL(s)) for s in range(30)] == [key(SQL(s)) for s in range(30)]
    assert SQL(0).question != SQL(0, "test").question


def test_held_out_schemas_share_no_names_with_training():
    def names(split):
        found = set()
        for seed in range(400):
            for ddl in SQL(seed, split).schema:
                found |= set(re.findall(r"\w+(?= (?:INTEGER|TEXT)\b)|(?<=TABLE )\w+", ddl))
        return found

    train, test = names("train"), names("test")
    assert len(train) > 100
    assert len(test) > 60
    assert train & test == {"id", "name"}


def test_the_words_of_the_question_rarely_work_as_sql():
    """Write the obvious query for `count` questions from the question alone."""
    solved = total = 0
    for seed in range(1500):
        env = SQL(seed, "test")
        if env.tag != "count":
            continue
        things, kind, value = re.fullmatch(
            r"How many (\w+) have the (.+) (\S+)\?", env.question
        ).groups()
        result = ask(
            env, f"SELECT COUNT(*) FROM {things} WHERE {kind.replace(' ', '_')} = '{value}'"
        )
        solved += env.score(result.splitlines()[-1])
        total += 1
    assert total > 80
    assert solved / total < 0.1


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE {T}",
        "DELETE FROM {T}",
        "UPDATE {T} SET id = 1",
        "INSERT INTO {T} (id) VALUES (999)",
        "CREATE TABLE x (y)",
        "ATTACH DATABASE 'leak.db' AS leak",
        "PRAGMA writable_schema = 1",
        "SELECT load_extension('x')",
        "SELECT zeroblob(1000000000)",
        "SELECT printf('%1000000000d', 1)",
        "VACUUM INTO 'leak.db'",
        "SELECT 1; DROP TABLE {T}",
    ],
)
def test_the_model_can_only_read(query, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = SQL(3)
    table = env.col["table"]
    before = ask(env, f"SELECT COUNT(*) FROM {table}")
    assert ask(env, query.format(T=table)).startswith("Error")
    assert ask(env, f"SELECT COUNT(*) FROM {table}") == before
    assert list(Path(tmp_path).iterdir()) == []


def test_endless_queries_are_stopped():
    env = SQL(0)
    t0 = time.perf_counter()
    reply = ask(
        env,
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n",
    )
    assert reply == "Error: interrupted"
    assert time.perf_counter() - t0 < 2


def test_results_are_short_and_readable():
    env = SQL(0)
    table = env.col["table"]
    rows = ask(env, f"SELECT * FROM {table}").splitlines()
    assert rows[0].startswith("id | ")
    assert rows[-1] == "... more rows"
    assert len(rows) == 2 + sql_env.MAX_ROWS
    assert ask(env, f"SELECT * FROM {table} WHERE id < 0") == "(no rows)"
    assert "NULL" in ask(env, f"SELECT NULL FROM {table} LIMIT 1")
    assert ask(env, "SELECT * FROM nowhere") == "Error: no such table: nowhere"
    long = ask(
        env,
        f"SELECT group_concat(id || id || id || id) FROM {table}, (SELECT 1 UNION SELECT 2 UNION SELECT 3)",
    )
    assert len(long) <= sql_env.MAX_CHARS + 10


def test_pragma_table_info_is_allowed():
    env = SQL(0)
    assert env.col["label"] in ask(env, f"PRAGMA table_info({env.col['table']})")


@pytest.mark.parametrize(
    ("gold", "answer", "reward"),
    [
        (42, "42", 1),
        (42, "There are 42 books.", 1),
        (42, "**42**", 1),
        (1234, "1,234", 1),
        (3.5, "The average is 3.50", 1),
        (3.33, "3.3333333", 1),
        (42, "43", 0),
        (42, "It is 42, not 43", 0),
        (42, "I could not find out.", 0),
        (42, "", 0),
        ("Red Falcon", "red falcon", 1),
        ("Red Falcon", "The answer is **Red Falcon**.", 1),
        ("Red Falcon", "Red Falcon or Blue Beetle", 0),
        ("Red Falcon", "Falcon", 0),
    ],
)
def test_scoring_accepts_any_wording_but_only_one_answer(gold, answer, reward):
    env = SQL(0)
    env.gold, env.others = gold, ["Red Falcon", "Blue Beetle"]
    assert env.score(answer) == reward


def test_no_constant_answer_scores_well():
    """An agent that never looks at the database must not collect reward."""
    envs = [SQL(s) for s in range(600)]
    best = max(sum(e.score(str(guess)) for e in envs) / len(envs) for guess in range(0, 80))
    assert best < 0.05
