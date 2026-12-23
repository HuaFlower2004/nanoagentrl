"""
A SQL agent environment: answer a question about a SQLite database you have never seen.

    python nanoagentrl.py --env sql_env:SQL --out runs/sql
    python sql_env.py 3                                      print task 3 with its solution

Every seed builds a new database and a new question. A database has a table of things (books, cars,
patients), a table of dated events that point to them (loans, repairs, visits) and an unrelated
table. Names of tables and columns, the date format and upper or lower case change from database to
database, and the question does not tell them. The agent has two tools: `schema` shows the tables,
`sql` runs a query. The first query that comes to mind often gives a wrong answer without an error,
because the value is 'POETRY' and not 'poetry', the date is 17/03/2024, or the shelf is NULL.

The test split uses four schema families that never occur in training. Except for `id` and `name`,
no table or column name appears in both splits (tests/test_sql_env.py checks this).
"""

from __future__ import annotations

import random
import re
import sqlite3
import sys
from dataclasses import dataclass

from nanoagentrl import Env, tool

PEOPLE = (
    "Ada Bruno Carla Deniz Elif Farid Greta Hugo Ines Jonas Kaya Lena Milo Nadia Omar Petra",
    "Abel Brandt Costa Dietz Engel Fischer Garcia Haas Ivanov Jansen Keller Lopez Meyer Novak",
)
TITLES = (
    "Silent Golden Broken Hidden Winter Distant Crimson Paper Velvet Hollow Burning Quiet",
    "River Garden Mirror Harbor Letter Forest Empire Window Station Orchard Signal Island",
)


@dataclass(frozen=True)
class Family:
    """The words of one domain. Of every space-separated list of SQL names, a database uses one."""

    thing: tuple[str, str]  # singular and plural
    table: str
    label: str  # column with the name of the thing
    names: tuple[str, str]  # a name is one of the first words and one of the second
    kind: tuple[str, str, str]  # a category: words in the question, columns, values
    size: tuple[str, str, int, int]  # a whole number: words in the question, columns, range
    extra: tuple[str, str]  # an attribute that is often NULL: words in the question, columns
    event: tuple[str, str]  # singular and plural
    event_table: str
    ref: str  # column that points from an event to its thing
    amount: tuple[str, str, int, int]  # a number per event, like size
    date: str


TRAIN = [
    Family(
        thing=("book", "books"),
        table="library_items book_catalog tbl_books",
        label="title book_title name",
        names=TITLES,
        kind=("genre", "genre category book_genre", "fantasy history poetry science travel"),
        size=("number of pages", "pages page_count num_pages", 80, 900),
        extra=("shelf", "shelf shelf_code shelf_no"),
        event=("loan", "loans"),
        event_table="checkouts book_loans loan_log",
        ref="book_id book_ref item_id",
        amount=("late fee", "fee late_fee fine_usd", 1, 30),
        date="loan_date loaned_on checkout_date",
    ),
    Family(
        thing=("dish", "dishes"),
        table="menu menu_items kitchen_list",
        label="dish dish_name name",
        names=(
            "Smoked Grilled Creamy Spicy Crispy Roasted Sweet Pickled Stuffed Glazed Braised "
            "Chilled",
            "Salmon Tofu Pumpkin Noodles Lamb Mushrooms Dumplings Beans Eggplant Rice Chicken "
            "Beets",
        ),
        kind=("course", "course menu_section course_type", "starter main dessert side drink"),
        size=("calorie count", "calories kcal energy_kcal", 90, 1200),
        extra=("allergen note", "allergens allergen_note allergy_info"),
        event=("order", "orders"),
        event_table="order_lines tickets dish_orders",
        ref="dish_id menu_id ordered_dish",
        amount=("bill", "bill order_total paid_eur", 6, 80),
        date="order_day ordered_at placed_on",
    ),
    Family(
        thing=("patient", "patients"),
        table="patient_list clients people_in_care",
        label="full_name patient name",
        names=PEOPLE,
        kind=("blood type", "blood_type blood_group abo_type", "A+ B+ O+ O- AB+"),
        size=("age", "age age_years years_old", 3, 97),
        extra=("phone number", "phone phone_no contact_number"),
        event=("visit", "visits"),
        event_table="appointments consultations visit_log",
        ref="patient_id patient_ref client_id",
        amount=("cost", "cost charge billed_amount", 40, 600),
        date="visit_date visited_at seen_on",
    ),
    Family(
        thing=("car", "cars"),
        table="vehicles fleet motor_pool",
        label="nickname car_name name",
        names=(
            "Red Blue Rusty Lucky Little Grand Old Swift Lazy Noisy Shiny Dusty",
            "Falcon Beetle Comet Badger Arrow Turtle Rocket Pony Hornet Moose Pebble Otter",
        ),
        kind=("fuel type", "fuel fuel_type engine", "petrol diesel electric hybrid gas"),
        size=("mileage", "mileage odometer km_driven", 2000, 260000),
        extra=("insurance number", "insurance_no policy insurance_id"),
        event=("repair", "repairs"),
        event_table="garage_jobs service_log workshop_visits",
        ref="car_id vehicle_id car_ref",
        amount=("price", "price repair_cost invoice_sum", 50, 2500),
        date="repair_date repaired_on service_day",
    ),
    Family(
        thing=("course", "courses"),
        table="classes lectures teaching_plan",
        label="course_name class_title name",
        names=(
            "Intro Applied Advanced Modern Practical Basic General Special Classic Formal Digital "
            "Global",
            "Logic Ethics Optics Genetics Finance Rhetoric Geometry Statistics Acoustics Botany "
            "Ecology Law",
        ),
        kind=("department", "department dept faculty", "physics biology economics arts medicine"),
        size=("number of seats", "seats capacity max_students", 12, 480),
        extra=("room", "room room_no classroom"),
        event=("exam", "exams"),
        event_table="exam_plan tests exam_sessions",
        ref="course_id class_id course_ref",
        amount=("duration in minutes", "minutes duration_min exam_length", 30, 240),
        date="exam_date held_on exam_day",
    ),
    Family(
        thing=("painting", "paintings"),
        table="artworks collection gallery_pieces",
        label="painting work_title name",
        names=TITLES,
        kind=("style", "style art_style movement", "baroque cubist impressionist gothic realist"),
        size=("height in centimeters", "height_cm height canvas_height", 20, 420),
        extra=("donor", "donor donated_by gift_of"),
        event=("restoration", "restorations"),
        event_table="conservation treatments restoration_log",
        ref="painting_id artwork_id work_ref",
        amount=("expense", "expense restoration_cost spent_usd", 200, 9000),
        date="restored_on treated_at work_date",
    ),
    Family(
        thing=("product", "products"),
        table="inventory articles goods",
        label="product product_name name",
        names=(
            "Compact Deluxe Mini Smart Heavy Eco Folding Portable Classic Pro Turbo Soft",
            "Lamp Kettle Chair Backpack Drill Blanket Speaker Tripod Mixer Ladder Clock Helmet",
        ),
        kind=(
            "product group",
            "product_group segment product_type",
            "kitchen office garden sport toys",
        ),
        size=("stock level", "stock units_in_stock on_hand", 0, 900),
        extra=("barcode", "barcode ean sku_code"),
        event=("sale", "sales"),
        event_table="receipts transactions sales_log",
        ref="product_id article_id sold_product",
        amount=("revenue", "revenue sale_amount net_total", 5, 700),
        date="sale_date sold_on sold_at",
    ),
    Family(
        thing=("member", "members"),
        table="gym_members subscribers clientele",
        label="member_name member name",
        names=PEOPLE,
        kind=("plan", "plan membership tier", "basic silver gold student family"),
        size=("monthly fee", "monthly_fee fee_per_month dues", 15, 140),
        extra=("emergency contact", "emergency_contact ice_contact next_of_kin"),
        event=("workout", "workouts"),
        event_table="training_log checkins workout_log",
        ref="member_id member_ref subscriber_id",
        amount=("calories burned", "calories_burned burned kcal_burned", 80, 1100),
        date="workout_date trained_on checkin_day",
    ),
]

TEST = [
    Family(
        thing=("animal", "animals"),
        table="zoo_animals residents creatures",
        label="animal_name called name",
        names=(
            "Tiny Mighty Sleepy Brave Fuzzy Clever Gentle Wild Happy Grumpy Curious Royal",
            "Bella Simba Coco Rex Luna Bruno Zazu Kiki Balu Nala Pip Oscar",
        ),
        kind=("class", "animal_class taxon species_group", "mammal bird reptile amphibian fish"),
        size=("weight in kilograms", "weight_kg body_weight mass_kg", 1, 4200),
        extra=("microchip number", "microchip chip_no chip_code"),
        event=("feeding", "feedings"),
        event_table="meals feeding_log food_given",
        ref="animal_id animal_ref fed_animal",
        amount=("amount of food in grams", "grams food_g portion_grams", 50, 9000),
        date="fed_on feeding_date meal_day",
    ),
    Family(
        thing=("ship", "ships"),
        table="vessels port_register harbor_list",
        label="ship_name vessel name",
        names=(
            "Northern Southern Pacific Baltic Coral Iron Emerald Silver Stormy Ocean Arctic Amber",
            "Star Pearl Dolphin Spirit Voyager Queen Trader Falcon Breeze Pioneer Horizon Crown",
        ),
        kind=("flag", "flag flag_state registered_in", "panama malta greece norway liberia"),
        size=("length in meters", "length_m loa_meters hull_length", 35, 400),
        extra=("captain", "captain skipper master_name"),
        event=("voyage", "voyages"),
        event_table="trips sailings voyage_log",
        ref="ship_id vessel_id ship_ref",
        amount=("cargo in tons", "cargo_tons tonnage load_t", 100, 9000),
        date="departed_on sailing_date departure_day",
    ),
    Family(
        thing=("movie", "movies"),
        table="films film_catalog cinema_titles",
        label="movie_title film_name name",
        names=TITLES,
        kind=("age rating", "age_rating certificate rated", "general teen mature adult kids"),
        size=("running time in minutes", "runtime running_time runtime_min", 62, 240),
        extra=("composer", "composer score_by music_credit"),
        event=("screening", "screenings"),
        event_table="showings cinema_program screening_log",
        ref="movie_id film_id movie_ref",
        amount=("number of tickets sold", "tickets_sold admissions attendance", 4, 420),
        date="screened_on show_date showing_day",
    ),
    Family(
        thing=("field", "fields"),
        table="plots farmland land_parcels",
        label="field_name plot_name name",
        names=(
            "North South Upper Lower Stony Long Sunny Shady Windy Old Wide Narrow",
            "Meadow Acre Hill Valley Pasture Ridge Bottom Corner Slope Terrace Marsh Creek",
        ),
        kind=("crop", "crop planted_crop crop_type", "wheat barley corn soy oats"),
        size=("area in hectares", "hectares area_ha surface_ha", 2, 310),
        extra=("irrigation system", "irrigation irrigation_type watering"),
        event=("harvest", "harvests"),
        event_table="yields crop_records harvest_log",
        ref="field_id plot_id field_ref",
        amount=("yield in tons", "tons yield_t harvested_tons", 3, 900),
        date="harvested_on harvest_date reaped_at",
    ),
]

# One of these is added to every database.
UNRELATED = {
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
# How a database stores a date, and the LIKE pattern that finds a month in it.
DATE_FORMATS = {
    "iso": ("{y}-{m:02d}-{d:02d}", "{y}-{m:02d}-%"),
    "european": ("{d:02d}/{m:02d}/{y}", "%/{m:02d}/{y}"),
    "compact": ("{y}{m:02d}{d:02d}", "{y}{m:02d}%"),
}
QUESTIONS = "rows maximum count average largest missing total month never busiest".split()

READ_ONLY = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
BLOCKED_FUNCTIONS = {"load_extension", "randomblob", "zeroblob", "printf", "format"}
MAX_ROWS, MAX_CHARS = 8, 600


class SQL(Env):
    system = (
        "Answer the question about a SQLite database that you have never seen. First look at its "
        "tables with the schema tool. Then write a query that computes the answer and run it with "
        "the sql tool. If it gives an error or no rows, check the names and the stored values, and "
        "try again: text and dates may be stored in another form than in the question. At the end, "
        "reply with the answer only: one number or one name."
    )
    tools = [
        tool("schema", "Show the tables of the database and their columns."),
        tool("sql", "Run one read-only SQLite query and return the rows.", query="string"),
    ]

    def __init__(self, seed: int, split: str = "train") -> None:
        rng = random.Random(f"sql/{split}/{seed}")
        self.tag = rng.choice(QUESTIONS)
        self.family = rng.choice(TRAIN if split == "train" else TEST)
        self._build(rng, split)
        self.others: list[str] = []  # wrong names that must not stand next to the right one
        self.question, self.gold, self.query = getattr(self, f"_ask_{self.tag}")(rng)
        self.db: sqlite3.Connection | None = None

    # ---- the database

    def _build(self, rng: random.Random, split: str) -> None:
        f = self.family
        pick = lambda names: rng.choice(names.split())
        self.table, self.label = pick(f.table), pick(f.label)
        self.kind, self.size, self.extra = pick(f.kind[1]), pick(f.size[1]), pick(f.extra[1])
        self.event_table, self.ref = pick(f.event_table), pick(f.ref)
        self.amount, self.date = pick(f.amount[1]), pick(f.date)
        self.date_format = rng.choice(list(DATE_FORMATS))
        case = rng.choice((str.lower, str.upper, str.title))

        first, second = (words.split() for words in f.names)
        names = rng.sample([f"{a} {b}" for a in first for b in second], rng.randint(20, 80))
        sizes = rng.sample(range(f.size[2], f.size[3] + 1), len(names))  # no two alike
        self.things = []  # (id, name, kind, size, extra)
        for i, (name, size) in enumerate(zip(names, sizes), start=1):
            kind = case(pick(f.kind[2]))
            extra = None if rng.random() < 0.3 else f"{rng.randint(100, 999)}-{i}"
            self.things.append((i, name, kind, size, extra))

        ids = range(1, len(names) + 1)
        used = rng.sample(ids, round(len(names) * rng.uniform(0.6, 0.9)))  # the rest has no events
        start = 12 * 2023 + rng.randrange(12)
        months = [((start + n) // 12, (start + n) % 12 + 1) for n in range(5)]
        self.events = []  # (id, thing, amount, (year, month, day))
        for i in range(1, rng.randint(60, 200)):
            thing, amount = rng.choice(used), rng.randint(*f.amount[2:])
            self.events.append((i, thing, amount, (*rng.choice(months), rng.randint(1, 28))))

        date_type = "INTEGER" if self.date_format == "compact" else "TEXT"
        self.schema = [
            f"CREATE TABLE {self.table} (id INTEGER PRIMARY KEY, {self.label} TEXT, "
            f"{self.kind} TEXT, {self.size} INTEGER, {self.extra} TEXT)",
            f"CREATE TABLE {self.event_table} (id INTEGER PRIMARY KEY, {self.ref} INTEGER, "
            f"{self.amount} INTEGER, {self.date} {date_type})",
            f"CREATE TABLE {rng.choice(UNRELATED[split])}",
        ]
        rng.shuffle(self.schema)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(":memory:")
        for ddl in self.schema:
            db.execute(ddl)
        stored = DATE_FORMATS[self.date_format][0]
        events = [(*e[:3], stored.format(y=e[3][0], m=e[3][1], d=e[3][2])) for e in self.events]
        db.executemany(f"INSERT INTO {self.table} VALUES (?, ?, ?, ?, ?)", self.things)
        db.executemany(f"INSERT INTO {self.event_table} VALUES (?, ?, ?, ?)", events)
        db.commit()
        # From here on the model writes the queries: reading only, no files, no endless recursion.
        budget = iter(range(200))
        db.set_authorizer(self._authorize)
        db.set_progress_handler(lambda: next(budget, None) is None, 10_000)
        return db

    @staticmethod
    def _authorize(action: int, _table: str | None, name: str | None, *_) -> int:
        allowed = action in READ_ONLY and (name or "").lower() not in BLOCKED_FUNCTIONS
        return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

    # ---- the questions. Each returns its text, the answer computed in Python, and a query for it.

    def _ask_rows(self, rng):
        question = f"How many {self.family.thing[1]} are there?"
        return question, len(self.things), f"SELECT COUNT(*) FROM {self.table}"

    def _ask_maximum(self, rng):
        question = f"What is the highest {self.family.size[0]} of any {self.family.thing[0]}?"
        gold = max(t[3] for t in self.things)
        return question, gold, f"SELECT MAX({self.size}) FROM {self.table}"

    def _ask_count(self, rng):
        f, kind = self.family, rng.choice(self.things)[2]
        question = f"How many {f.thing[1]} have the {f.kind[0]} {kind.lower()}?"
        gold = sum(t[2] == kind for t in self.things)
        where = f"{self.kind} LIKE '{kind.lower()}'"
        return question, gold, f"SELECT COUNT(*) FROM {self.table} WHERE {where}"

    def _ask_average(self, rng):
        f, kind = self.family, rng.choice(self.things)[2]
        what = f"the average {f.size[0]} of all {f.thing[1]} with the {f.kind[0]} {kind.lower()}"
        sizes = [t[3] for t in self.things if t[2] == kind]
        query = f"SELECT ROUND(AVG({self.size}), 2) FROM {self.table}"
        query += f" WHERE {self.kind} LIKE '{kind.lower()}'"
        return f"What is {what}? Round to 2 decimals.", round(sum(sizes) / len(sizes), 2), query

    def _ask_largest(self, rng):
        question = f"Which {self.family.thing[0]} has the highest {self.family.size[0]}?"
        self.others = [t[1] for t in self.things]
        gold = max(self.things, key=lambda t: t[3])[1]
        query = f"SELECT {self.label} FROM {self.table} ORDER BY {self.size} DESC LIMIT 1"
        return question, gold, query

    def _ask_missing(self, rng):
        question = f"How many {self.family.thing[1]} have no {self.family.extra[0]} on record?"
        gold = sum(t[4] is None for t in self.things)
        return question, gold, f"SELECT COUNT(*) FROM {self.table} WHERE {self.extra} IS NULL"

    def _ask_total(self, rng):
        f, thing = self.family, rng.choice(self.events)[1]
        name = self.things[thing - 1][1]
        what = f"the total {f.amount[0]} of all {f.event[1]} of the {f.thing[0]} {name}"
        gold = sum(e[2] for e in self.events if e[1] == thing)
        query = f"SELECT SUM(e.{self.amount}) FROM {self._joined()} WHERE t.{self.label} = '{name}'"
        return f"What is {what}?", gold, query

    def _ask_month(self, rng):
        y, m, _ = rng.choice(self.events)[3]
        question = f"How many {self.family.event[1]} took place in {MONTHS[m - 1]} {y}?"
        gold = sum(e[3][:2] == (y, m) for e in self.events)
        pattern = DATE_FORMATS[self.date_format][1].format(y=y, m=m)
        query = f"SELECT COUNT(*) FROM {self.event_table} WHERE {self.date} LIKE '{pattern}'"
        return question, gold, query

    def _ask_never(self, rng):
        question = f"How many {self.family.thing[1]} have no {self.family.event[1]} at all?"
        gold = len(self.things) - len({e[1] for e in self.events})
        used = f"SELECT {self.ref} FROM {self.event_table}"
        return question, gold, f"SELECT COUNT(*) FROM {self.table} WHERE id NOT IN ({used})"

    def _ask_busiest(self, rng):
        question = f"Which {self.family.thing[0]} has the most {self.family.event[1]}?"
        n_events = {t[0]: sum(e[1] == t[0] for e in self.events) for t in self.things}
        top = max(n_events, key=n_events.get)
        if sorted(n_events.values())[-2] == n_events[top]:  # a tie: give one of them a clear lead
            last, date = len(self.events), self.events[0][3]
            self.events += [(last + n, top, self.family.amount[2], date) for n in (1, 2)]
        self.others = [t[1] for t in self.things]
        query = f"SELECT t.{self.label} FROM {self._joined()} GROUP BY t.id"
        return question, self.things[top - 1][1], f"{query} ORDER BY COUNT(*) DESC LIMIT 1"

    def _joined(self) -> str:
        return f"{self.event_table} e JOIN {self.table} t ON e.{self.ref} = t.id"

    # ---- what the model sees and how it is graded

    def call(self, name: str, args: dict) -> str:
        if name == "schema":
            return "\n".join(self.schema)
        self.db = self.db or self.connect()
        try:
            cursor = self.db.execute(str(args["query"]))
            rows = cursor.fetchmany(MAX_ROWS + 1)
        except sqlite3.Error as e:
            return f"Error: {e}"
        if not rows:
            return "(no rows)"
        show = lambda row: " | ".join("NULL" if v is None else str(v) for v in row)
        lines = [show(d[0] for d in cursor.description), *map(show, rows[:MAX_ROWS])]
        if len(rows) > MAX_ROWS:
            lines.append("... more rows")
        text = "\n".join(lines)
        return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + " ... (cut)"

    def score(self, answer: str) -> float:
        """Compare by value. Any wording is fine, but only one answer may be given."""
        if isinstance(self.gold, str):
            named = [n for n in self.others if n.lower() in answer.lower()]
            return float(named == [self.gold])
        numbers = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", answer))
        return float(bool(numbers) and abs(float(numbers[-1]) - self.gold) < 0.011)


if __name__ == "__main__":
    task = SQL(int(sys.argv[1]) if len(sys.argv) > 1 else 0, *sys.argv[2:3])
    print("\n".join(task.schema))
    print(f"\nquestion  {task.question}\nquery     {task.query}\ngold      {task.gold}\n")
    print(task.call("sql", {"query": task.query}))
