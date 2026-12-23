import random

from nanoagentrl import Env, tool

SERVICES = "billing search mail login maps photos payments chat video orders".split()


class Find(Env):
    """Look up a setting in a small tree of files."""

    system = (
        "Answer the question about the files on a server. List a directory with ls, starting with "
        "the path /. Read a file with cat. At the end, reply with the number only."
    )
    tools = [
        tool("ls", "List a directory.", path="string"),
        tool("cat", "Print a file.", path="string"),
    ]

    def __init__(self, seed, split="train"):
        rng = random.Random(f"find/{split}/{seed}")
        self.files = {}
        for name in rng.sample(SERVICES, 5):
            folder = rng.choice(["/apps/live", "/apps/test", "/old"])
            port, backup = rng.sample(range(1000, 10000), 2)
            self.files[f"{folder}/{name}.conf"] = f"backup_port = {backup}\nport = {port}"
        path = rng.choice(list(self.files))
        self.question = f"On which port does {path.split('/')[-1][:-5]} listen?"
        self.gold = self.files[path].split()[-1]

    def call(self, name, args):
        path = "/" + args["path"].strip("/")
        if name == "cat":
            return self.files[path]  # a wrong path raises KeyError, which the model gets to read
        inside = path.rstrip("/") + "/"
        found = {p[len(inside) :].split("/")[0] for p in self.files if p.startswith(inside)}
        return "\n".join(sorted(found)) or "Error: no such directory"

    def score(self, answer):
        return float(answer.split()[-1:] == [self.gold])
