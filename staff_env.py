import random
import re

from nanoagentrl import Env, tool

NAMES = {
    "train": "Ada Bruno Carla Deniz Elif Farid Greta Hugo Ines Jonas".split(),
    "test": "Kaya Lena Milo Nadia Omar Petra Quentin Rosa Sven Tara".split(),
}


class Staff(Env):
    """Follow a chain of managers: what is the room of the manager of the manager of Ada?"""

    system = (
        "Answer the question about the staff of a company. First find out who the question is "
        "about: look up the manager of a person with the manager tool, if necessary several "
        "times. Then look up the room of this person with the room tool. At the end, reply with "
        "the room number only."
    )
    tools = [
        tool("manager", "Return the name of the manager of a person.", person="string"),
        tool("room", "Return the room number of a person.", person="string"),
    ]

    def __init__(self, seed, split="train"):
        rng = random.Random(f"staff/{split}/{seed}")
        names, rooms = rng.sample(NAMES[split], 10), rng.sample(range(100, 1000), 10)
        self.manager = {name: names[i - 1] for i, name in enumerate(names)}
        self.room = dict(zip(names, rooms))
        person, steps = rng.choice(names), rng.randint(0, 3)
        self.question = f"What is the room of {'the manager of ' * steps}{person}?"
        self.tag = f"managers={steps}"  # evaluation prints the success rate for every tag
        for _ in range(steps):
            person = self.manager[person]
        self.gold = str(self.room[person])

    def call(self, name, args):
        table = self.manager if name == "manager" else self.room
        return str(table[args["person"]])  # KeyError for a wrong name: the model gets to read it

    def score(self, answer):
        return float(re.findall(r"\d+", answer)[-1:] == [self.gold])
