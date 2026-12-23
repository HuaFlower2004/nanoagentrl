"""
A SQL agent environment: answer a question about a SQLite database you have never seen.

    python nanoagentrl.py --env sql_env:SQL --out runs/sql
    python sql_env.py 3                                       print task 3 and its solution

Every seed builds a new database and a new question. A database has a table of things (books, cars,
patients), a table of dated events that point to them (loans, repairs, visits) and an unrelated table.
Names of tables and columns, date format and upper/lower case change from database to database, and the
question never tells them. So the first query that comes to mind usually fails: the column has another
name, the date is stored as 17/03/2024, the value is 'POETRY' and not 'poetry', the shelf is NULL.

The test split uses four schema families that never occur in training. Except for `id` and `name`, no
table or column name appears in both splits (tests/test_sql_env.py checks this).
"""

from __future__ import annotations

import random
import re
import sqlite3
import sys
from dataclasses import dataclass

from nanoagentrl import Env


@dataclass(frozen=True)
class Family:
    """The words of one domain. Plain strings go into questions, tuples are candidate SQL names."""

    thing: str
    things: str
    table: tuple[str, ...]
    label: tuple[str, ...]  # column with the thing's name
    names: tuple[str, str]  # pools the names are made of: "first words" x "second words"
    kind: str  # a category
    kind_col: tuple[str, ...]
    kinds: tuple[str, ...]
    size: str  # a whole number
    size_col: tuple[str, ...]
    size_range: tuple[int, int]
    extra: str  # may be NULL
    extra_col: tuple[str, ...]
    event: str
    events: str
    event_table: tuple[str, ...]
    ref: tuple[str, ...]  # column that points from the event to the thing
    amount: str
    amount_col: tuple[str, ...]
    amount_range: tuple[int, int]
    date_col: tuple[str, ...]


PEOPLE = (
    "Ada Bruno Carla Deniz Elif Farid Greta Hugo Ines Jonas Kaya Lena Milo Nadia Omar Petra",
    "Abel Brandt Costa Dietz Engel Fischer Garcia Haas Ivanov Jansen Keller Lopez Meyer Novak",
)
TITLES = (
    "Silent Golden Broken Hidden Winter Distant Crimson Paper Velvet Hollow Burning Quiet",
    "River Garden Mirror Harbor Letter Forest Empire Window Station Orchard Signal Island",
)

TRAIN = [
    Family(
        "book", "books", ("books", "book", "library_items"), ("title", "book_title", "name"), TITLES,
        "genre", ("genre", "category", "book_genre"), ("fantasy", "history", "poetry", "science", "travel"),
        "number of pages", ("pages", "page_count", "num_pages"), (80, 900),
        "shelf", ("shelf", "shelf_code", "shelf_no"),
        "loan", "loans", ("loans", "book_loans", "checkouts"), ("book_id", "book_ref", "item_id"),
        "late fee", ("fee", "late_fee", "fine_usd"), (1, 30), ("loan_date", "loaned_on", "checkout_date"),
    ),
    Family(
        "dish", "dishes", ("dishes", "menu", "menu_items"), ("dish", "dish_name", "name"),
        ("Smoked Grilled Creamy Spicy Crispy Roasted Sweet Pickled Stuffed Glazed Braised Chilled",
         "Salmon Tofu Pumpkin Noodles Lamb Mushrooms Dumplings Beans Eggplant Rice Chicken Beets"),
        "course", ("course", "menu_section", "course_type"), ("starter", "main", "dessert", "side", "drink"),
        "calorie count", ("calories", "kcal", "energy_kcal"), (90, 1200),
        "allergen note", ("allergens", "allergen_note", "allergy_info"),
        "order", "orders", ("orders", "order_lines", "tickets"), ("dish_id", "menu_id", "ordered_dish"),
        "bill", ("bill", "order_total", "paid_eur"), (6, 80), ("order_day", "ordered_at", "placed_on"),
    ),
    Family(
        "patient", "patients", ("patients", "patient_list", "clients"), ("full_name", "patient", "name"), PEOPLE,
        "blood type", ("blood_type", "blood_group", "abo_type"), ("A+", "B+", "O+", "O-", "AB+"),
        "age", ("age", "age_years", "years_old"), (3, 97),
        "phone number", ("phone", "phone_no", "contact_number"),
        "visit", "visits", ("visits", "appointments", "consultations"), ("patient_id", "patient_ref", "client_id"),
        "cost", ("cost", "charge", "billed_amount"), (40, 600), ("visit_date", "visited_at", "seen_on"),
    ),
    Family(
        "car", "cars", ("cars", "vehicles", "fleet"), ("nickname", "car_name", "name"),
        ("Red Blue Rusty Lucky Little Grand Old Swift Lazy Noisy Shiny Dusty",
         "Falcon Beetle Comet Badger Arrow Turtle Rocket Pony Hornet Moose Pebble Otter"),
        "fuel type", ("fuel", "fuel_type", "engine"), ("petrol", "diesel", "electric", "hybrid", "gas"),
        "mileage", ("mileage", "odometer", "km_driven"), (2000, 260000),
        "insurance number", ("insurance_no", "policy", "insurance_id"),
        "repair", "repairs", ("repairs", "garage_jobs", "service_log"), ("car_id", "vehicle_id", "car_ref"),
        "price", ("price", "repair_cost", "invoice_sum"), (50, 2500), ("repair_date", "repaired_on", "service_day"),
    ),
    Family(
        "course", "courses", ("courses", "classes", "lectures"), ("course_name", "class_title", "name"),
        ("Intro Applied Advanced Modern Practical Basic General Special Classic Formal Digital Global",
         "Logic Ethics Optics Genetics Finance Rhetoric Geometry Statistics Acoustics Botany Ecology Law"),
        "department", ("department", "dept", "faculty"), ("physics", "biology", "economics", "arts", "medicine"),
        "number of seats", ("seats", "capacity", "max_students"), (12, 480),
        "room", ("room", "room_no", "classroom"),
        "exam", "exams", ("exams", "exam_plan", "tests"), ("course_id", "class_id", "course_ref"),
        "duration in minutes", ("minutes", "duration_min", "exam_length"), (30, 240), ("exam_date", "held_on", "exam_day"),
    ),
    Family(
        "painting", "paintings", ("paintings", "artworks", "collection"), ("painting", "work_title", "name"), TITLES,
        "style", ("style", "art_style", "movement"), ("baroque", "cubist", "impressionist", "gothic", "realist"),
        "height in centimeters", ("height_cm", "height", "canvas_height"), (20, 420),
        "donor", ("donor", "donated_by", "gift_of"),
        "restoration", "restorations", ("restorations", "conservation", "treatments"), ("painting_id", "artwork_id", "work_ref"),
        "expense", ("expense", "restoration_cost", "spent_usd"), (200, 9000), ("restored_on", "treated_at", "work_date"),
    ),
    Family(
        "product", "products", ("products", "inventory", "articles"), ("product", "product_name", "name"),
        ("Compact Deluxe Mini Smart Heavy Eco Folding Portable Classic Pro Turbo Soft",
         "Lamp Kettle Chair Backpack Drill Blanket Speaker Tripod Mixer Ladder Clock Helmet"),
        "product group", ("product_group", "segment", "product_type"), ("kitchen", "office", "garden", "sport", "toys"),
        "stock level", ("stock", "units_in_stock", "on_hand"), (0, 900),
        "barcode", ("barcode", "ean", "sku_code"),
        "sale", "sales", ("sales", "receipts", "transactions"), ("product_id", "article_id", "sold_product"),
        "revenue", ("revenue", "sale_amount", "net_total"), (5, 700), ("sale_date", "sold_on", "sold_at"),
    ),
    Family(
        "member", "members", ("members", "gym_members", "subscribers"), ("member_name", "member", "name"), PEOPLE,
        "plan", ("plan", "membership", "tier"), ("basic", "silver", "gold", "student", "family"),
        "monthly fee", ("monthly_fee", "fee_per_month", "dues"), (15, 140),
        "emergency contact", ("emergency_contact", "ice_contact", "next_of_kin"),
        "workout", "workouts", ("workouts", "training_log", "checkins"), ("member_id", "member_ref", "subscriber_id"),
        "calories burned", ("calories_burned", "burned", "kcal_burned"), (80, 1100), ("workout_date", "trained_on", "checkin_day"),
    ),
]  # fmt: skip

TEST = [
    Family(
        "animal", "animals", ("animals", "zoo_animals", "residents"), ("animal_name", "called", "name"),
        ("Tiny Mighty Sleepy Brave Fuzzy Clever Gentle Wild Happy Grumpy Curious Royal",
         "Bella Simba Coco Rex Luna Bruno Zazu Kiki Balu Nala Pip Oscar"),
        "class", ("animal_class", "taxon", "species_group"), ("mammal", "bird", "reptile", "amphibian", "fish"),
        "weight in kilograms", ("weight_kg", "body_weight", "mass_kg"), (1, 4200),
        "microchip number", ("microchip", "chip_no", "chip_code"),
        "feeding", "feedings", ("feedings", "meals", "feeding_log"), ("animal_id", "animal_ref", "fed_animal"),
        "amount of food in grams", ("grams", "food_g", "portion_grams"), (50, 9000), ("fed_on", "feeding_date", "meal_day"),
    ),
    Family(
        "ship", "ships", ("ships", "vessels", "port_register"), ("ship_name", "vessel", "name"),
        ("Northern Southern Pacific Baltic Coral Iron Emerald Silver Stormy Ocean Arctic Amber",
         "Star Pearl Dolphin Spirit Voyager Queen Trader Falcon Breeze Pioneer Horizon Crown"),
        "flag", ("flag", "flag_state", "registered_in"), ("panama", "malta", "greece", "norway", "liberia"),
        "length in meters", ("length_m", "loa_meters", "hull_length"), (35, 400),
        "captain", ("captain", "skipper", "master_name"),
        "voyage", "voyages", ("voyages", "trips", "sailings"), ("ship_id", "vessel_id", "ship_ref"),
        "cargo in tons", ("cargo_tons", "tonnage", "load_t"), (100, 9000), ("departed_on", "sailing_date", "departure_day"),
    ),
    Family(
        "movie", "movies", ("movies", "films", "film_catalog"), ("movie_title", "film_name", "name"), TITLES,
        "age rating", ("age_rating", "certificate", "rated"), ("general", "teen", "mature", "adult", "kids"),
        "running time in minutes", ("runtime", "running_time", "runtime_min"), (62, 240),
        "composer", ("composer", "score_by", "music_credit"),
        "screening", "screenings", ("screenings", "showings", "cinema_program"), ("movie_id", "film_id", "movie_ref"),
        "number of tickets sold", ("tickets_sold", "admissions", "attendance"), (4, 420), ("screened_on", "show_date", "showing_day"),
    ),
    Family(
        "field", "fields", ("fields", "plots", "farmland"), ("field_name", "plot_name", "name"),
        ("North South Upper Lower Stony Long Sunny Shady Windy Old Wide Narrow",
         "Meadow Acre Hill Valley Pasture Ridge Bottom Corner Slope Terrace Marsh Creek"),
        "crop", ("crop", "planted_crop", "crop_type"), ("wheat", "barley", "corn", "soy", "oats"),
        "area in hectares", ("hectares", "area_ha", "surface_ha"), (2, 310),
        "irrigation system", ("irrigation", "irrigation_type", "watering"),
        "harvest", "harvests", ("harvests", "yields", "crop_records"), ("field_id", "plot_id", "field_ref"),
        "yield in tons", ("tons", "yield_t", "harvested_tons"), (3, 900), ("harvested_on", "harvest_date", "reaped_at"),
    ),
]  # fmt: skip

# Unrelated tables, one per database.
NOISE = {
    "train": [
        "staff (id INTEGER, first_name TEXT, salary INTEGER)",
        "settings (keyword TEXT, setting TEXT)",
    ],
    "test": [
        "suppliers (id INTEGER, company TEXT, city TEXT)",
        "audit_trail (entry INTEGER, message TEXT)",
    ],
}
MONTHS = (
    "January February March April May June July August September October November December"
).split()
DATE_FORMATS = {
    "iso": "{y}-{m:02d}-{d:02d}",
    "european": "{d:02d}/{m:02d}/{y}",
    "compact": "{y}{m:02d}{d:02d}",
}
MONTH_PATTERNS = {"iso": "{y}-{m:02d}-%", "european": "%/{m:02d}/{y}", "compact": "{y}{m:02d}%"}
EASY = ("rows", "maximum")  # solved by luck now and then, which is where learning can start
QUESTIONS = (
    *EASY,
    *EASY,
    "count",
    "average",
    "largest",
    "missing",
    "total",
    "month",
    "never",
    "busiest",
)

ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
MAX_ROWS, MAX_CHARS = 8, 600


class SQL(Env):
    system = (
        "Answer the question with the sql tool. The database is new to you. Always start with the query "
        "SELECT name, sql FROM sqlite_master to see the tables and their columns. Next, write a query "
        "that computes the answer. If it gives an error or no rows, check the names and the stored "
        "values, and try again: text and dates may be stored in another form than in the question. At "
        "the end, reply with the answer only: one number or one name."
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "sql",
                "description": "Run one read-only SQLite query and return the rows.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]

    def __init__(self, seed: int, split: str = "train") -> None:
        rng = random.Random(f"sql/{split}/{seed}")
        self.tag = rng.choice(QUESTIONS)
        self._build(rng, rng.choice(TRAIN if split == "train" else TEST), split)
        self._ask(rng)
        self.db: sqlite3.Connection | None = None

    def _build(self, rng: random.Random, fam: Family, split: str) -> None:
        self.family = fam
        # Columns: name, category, size, optional attribute; reference, amount, date.
        pick = {
            f: rng.choice(getattr(fam, f))
            for f in ("table", "label", "kind_col", "size_col", "extra_col")
        }
        pick |= {
            f: rng.choice(getattr(fam, f)) for f in ("event_table", "ref", "amount_col", "date_col")
        }
        self.col = pick
        self.date_format = rng.choice(list(DATE_FORMATS))
        case = rng.choice((str.lower, str.upper, str.title))
        first, second = (pool.split() for pool in fam.names)
        names = rng.sample([f"{a} {b}" for a in first for b in second], rng.randint(20, 80))
        sizes = rng.sample(range(fam.size_range[0], fam.size_range[1] + 1), len(names))
        self.things = [
            (i, name, case(rng.choice(fam.kinds)), size, None if rng.random() < 0.3 else f"{rng.randint(100, 999)}-{i}")
            for i, (name, size) in enumerate(zip(names, sizes, strict=True), start=1)
        ]  # fmt: skip
        with_events = rng.sample(
            range(1, len(names) + 1), round(len(names) * rng.uniform(0.6, 0.9))
        )
        months = [divmod(24 * 1000 + rng.randrange(12) + n, 12) for n in range(5)]  # five in a row
        months = [(2023 + y - 2000, m + 1) for y, m in months]
        self.events = [
            (i, rng.choice(with_events), rng.randint(*fam.amount_range), (*rng.choice(months), rng.randint(1, 28)))
            for i in range(1, rng.randint(60, 200))
        ]  # fmt: skip
        c, date = pick, "INTEGER" if self.date_format == "compact" else "TEXT"
        self.schema = [
            f"CREATE TABLE {c['table']} (id INTEGER PRIMARY KEY, {c['label']} TEXT, {c['kind_col']} TEXT, "
            f"{c['size_col']} INTEGER, {c['extra_col']} TEXT)",
            f"CREATE TABLE {c['event_table']} (id INTEGER PRIMARY KEY, {c['ref']} INTEGER, "
            f"{c['amount_col']} INTEGER, {c['date_col']} {date})",
            f"CREATE TABLE {rng.choice(NOISE[split])}",
        ]
        rng.shuffle(self.schema)

    def _ask(self, rng: random.Random) -> None:
        """Write the question, its answer (computed in Python) and a query that finds it."""
        f, c, things, events = self.family, self.col, self.things, self.events
        T, E = c["table"], c["event_table"]
        kind = rng.choice([t[2] for t in things])
        by_id = {t[0]: t for t in things}
        self.others: list[str] = []  # wrong answers that must not show up next to the right one
        if self.tag == "rows":
            self.question = f"How many {f.things} are there?"
            self.gold = len(things)
            self.query = f"SELECT COUNT(*) FROM {T}"
        elif self.tag == "maximum":
            self.question = f"What is the highest {f.size} of any {f.thing}?"
            self.gold = max(t[3] for t in things)
            self.query = f"SELECT MAX({c['size_col']}) FROM {T}"
        elif self.tag == "count":
            self.question = f"How many {f.things} have the {f.kind} {kind.lower()}?"
            self.gold = sum(t[2] == kind for t in things)
            self.query = f"SELECT COUNT(*) FROM {T} WHERE {c['kind_col']} LIKE '{kind.lower()}'"
        elif self.tag == "average":
            self.question = f"What is the average {f.size} of all {f.things} with the {f.kind} {kind.lower()}? Round to 2 decimals."
            sizes = [t[3] for t in things if t[2] == kind]
            self.gold = round(sum(sizes) / len(sizes), 2)
            self.query = f"SELECT ROUND(AVG({c['size_col']}), 2) FROM {T} WHERE {c['kind_col']} LIKE '{kind.lower()}'"
        elif self.tag == "largest":
            self.question = f"Which {f.thing} has the highest {f.size}?"
            self.gold = max(things, key=lambda t: t[3])[1]
            self.others = [t[1] for t in things]
            self.query = f"SELECT {c['label']} FROM {T} ORDER BY {c['size_col']} DESC LIMIT 1"
        elif self.tag == "missing":
            self.question = f"How many {f.things} have no {f.extra} on record?"
            self.gold = sum(t[4] is None for t in things)
            self.query = f"SELECT COUNT(*) FROM {T} WHERE {c['extra_col']} IS NULL"
        elif self.tag == "total":
            name = by_id[rng.choice(events)[1]][1]
            self.question = (
                f"What is the total {f.amount} of all {f.events} of the {f.thing} {name}?"
            )
            self.gold = sum(e[2] for e in events if by_id[e[1]][1] == name)
            self.query = (
                f"SELECT SUM(e.{c['amount_col']}) FROM {E} e JOIN {T} t ON e.{c['ref']} = t.id "
                f"WHERE t.{c['label']} = '{name}'"
            )
        elif self.tag == "month":
            y, m, _ = rng.choice(events)[3]
            self.question = f"How many {f.events} took place in {MONTHS[m - 1]} {y}?"
            self.gold = sum(e[3][:2] == (y, m) for e in events)
            pattern = MONTH_PATTERNS[self.date_format].format(y=y, m=m)
            self.query = f"SELECT COUNT(*) FROM {E} WHERE {c['date_col']} LIKE '{pattern}'"
        elif self.tag == "never":
            self.question = f"How many {f.things} have no {f.events} at all?"
            self.gold = len(things) - len({e[1] for e in events})
            self.query = f"SELECT COUNT(*) FROM {T} WHERE id NOT IN (SELECT {c['ref']} FROM {E})"
        else:
            name = {t[1]: sum(e[1] == t[0] for e in events) for t in things}
            top = sorted(name.values())[-2:]
            if top[0] == top[1]:  # a tie has no single answer: give the first thing two more events
                events += [(len(events) + n, 1 + list(name.values()).index(top[1]), f.amount_range[0], events[0][3]) for n in (1, 2)]  # fmt: skip
                name[things[events[-1][1] - 1][1]] += 2
            self.question = f"Which {f.thing} has the most {f.events}?"
            self.gold = max(name, key=name.get)
            self.others = list(name)
            self.query = (
                f"SELECT t.{c['label']} FROM {E} e JOIN {T} t ON e.{c['ref']} = t.id "
                f"GROUP BY t.id ORDER BY COUNT(*) DESC LIMIT 1"
            )

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(":memory:")
        for ddl in self.schema:
            db.execute(ddl)
        fmt = DATE_FORMATS[self.date_format]
        dated = [
            (i, ref, amount, fmt.format(y=y, m=m, d=d)) for i, ref, amount, (y, m, d) in self.events
        ]
        db.executemany(f"INSERT INTO {self.col['table']} VALUES (?, ?, ?, ?, ?)", self.things)
        db.executemany(f"INSERT INTO {self.col['event_table']} VALUES (?, ?, ?, ?)", dated)
        db.commit()
        # From here on the model writes the queries: reading only, no files, no endless recursion.
        budget = iter(range(200))
        db.set_authorizer(lambda action, a, b, *_: self._authorize(action, a, b))
        db.set_progress_handler(lambda: next(budget, None) is None, 10_000)
        return db

    @staticmethod
    def _authorize(action: int, arg1: str | None, arg2: str | None) -> int:
        blocked = {"load_extension", "randomblob", "zeroblob", "printf", "format"}
        table_info = action == sqlite3.SQLITE_PRAGMA and (arg1 or "").startswith("table_")
        ok = (action in ALLOWED and (arg2 or "").lower() not in blocked) or table_info
        return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY

    def call(self, name: str, args: dict) -> str:
        self.db = self.db or self.connect()
        try:
            cursor = self.db.execute(str(args["query"]))
            rows = cursor.fetchmany(MAX_ROWS + 1)
        except sqlite3.Error as e:
            return f"Error: {e}"
        if not rows:
            return "(no rows)"
        lines = [" | ".join(d[0] for d in cursor.description)]
        lines += [
            " | ".join("NULL" if v is None else str(v) for v in row) for row in rows[:MAX_ROWS]
        ]
        if len(rows) > MAX_ROWS:
            lines.append("... more rows")
        text = "\n".join(lines)
        return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + " ... (cut)"

    def score(self, answer: str) -> float:
        """Compare by value. Any wording is fine, but only one answer may be given."""
        if isinstance(self.gold, str):
            said = [n for n in self.others if n.lower() in answer.lower()]
            return float(said == [self.gold])
        numbers = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", answer))
        return float(bool(numbers) and abs(float(numbers[-1]) - self.gold) < 0.011)


if __name__ == "__main__":
    task = SQL(
        int(sys.argv[1]) if len(sys.argv) > 1 else 0, sys.argv[2] if len(sys.argv) > 2 else "train"
    )
    print(
        "\n".join(task.schema),
        f"\n\nQ: {task.question}\nSQL: {task.query}\n{task.call('sql', {'query': task.query})}",
    )
    print(f"gold: {task.gold}")
