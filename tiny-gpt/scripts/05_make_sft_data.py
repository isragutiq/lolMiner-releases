"""Step 5: generate varied, template-based chat examples for fine-tuning -> data/sft/chat.jsonl.

Categories: greetings, simple questions, short rewrites, "I don't know" answers, JSON tasks
(about 20%) and some two-turn chats. Each example records the template ("group") it came from,
so 06_finetune.py can keep near-identical examples on one side of the train/validation split.

To add your own examples, put another .jsonl file in data/sft/ with one conversation per line:
  {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
06_finetune.py reads every .jsonl file in that folder."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import cli, resolve
from src.data import DEFAULT_SYSTEM, JSON_SYSTEM, write_jsonl

OTHER_SYSTEMS = ["You are a friendly assistant.", "You are a helpful assistant. Keep answers short.",
                 "You are a concise, polite assistant."]
NAMES = ["Alice", "Ben", "Carla", "Dev", "Elena", "Farid", "Grace", "Hugo", "Ines", "Jonas", "Keiko", "Liam",
         "Maya", "Nico", "Olga", "Pedro", "Rania", "Sven", "Tara", "Umar", "Vera", "Wen", "Yusuf", "Zoe"]
SURNAMES = ["Okafor", "Lindqvist", "Moreau", "Tanaka", "Kowalski", "Haddad", "Petrov", "Silva"]
CITIES = [("Paris", "France"), ("Lisbon", "Portugal"), ("Tokyo", "Japan"), ("Nairobi", "Kenya"), ("Lima", "Peru"),
          ("Oslo", "Norway"), ("Cairo", "Egypt"), ("Toronto", "Canada"), ("Madrid", "Spain"), ("Hanoi", "Vietnam"),
          ("Dublin", "Ireland"), ("Seoul", "South Korea"), ("Rome", "Italy"), ("Accra", "Ghana"),
          ("Quito", "Ecuador"), ("Vienna", "Austria")]
ITEMS = ["lamp", "chair", "notebook", "backpack", "kettle", "umbrella", "desk fan", "teapot", "pillow", "mug", "pen"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "gray", "pink"]
ANIMALS = ["cat", "dog", "rabbit", "parrot", "hamster", "goldfish", "turtle", "horse"]
PET_NAMES = ["Biscuit", "Pepper", "Luna", "Max", "Mochi", "Ziggy", "Olive", "Rex", "Noodle", "Pip"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
OPPOSITES = [("hot", "cold"), ("big", "small"), ("fast", "slow"), ("happy", "sad"), ("light", "dark"),
             ("open", "closed"), ("early", "late"), ("full", "empty"), ("up", "down"), ("old", "new"),
             ("hard", "soft"), ("loud", "quiet"), ("wet", "dry"), ("north", "south")]
PLURALS = [("cat", "cats"), ("box", "boxes"), ("child", "children"), ("mouse", "mice"), ("leaf", "leaves"),
           ("city", "cities"), ("foot", "feet"), ("tooth", "teeth"), ("bus", "buses"), ("person", "people"),
           ("knife", "knives"), ("baby", "babies")]
VERBS = [("walk", "walked", "to the park"), ("cook", "cooked", "dinner"), ("play", "played", "the piano"),
         ("clean", "cleaned", "the kitchen"), ("visit", "visited", "my aunt"), ("paint", "painted", "the fence"),
         ("watch", "watched", "a movie"), ("fix", "fixed", "the bike"), ("call", "called", "my friend"),
         ("open", "opened", "the window")]
SENTENCES = ["the quick brown fox jumps over the lazy dog", "my sister plays the violin on sundays",
             "we are going to the beach tomorrow", "this soup needs more salt", "the train leaves at nine",
             "please water the plants", "the library is closed today", "our team won the match",
             "the cat is sleeping on the sofa", "the river is very cold in spring", "he forgot his umbrella again"]
COMMANDS = ["send me the report", "close the door", "call me back", "check my email", "turn down the music",
            "bring some water", "wait here", "explain it again", "move your car", "help me with this box"]
FILLERS = ["I just wanted to let you know that", "Please be aware that", "It is important to remember that",
           "As you may already know,", "I think it is worth mentioning that"]
SHORT_FACTS = ["the meeting starts at noon", "the shop closes at six", "the printer is out of paper",
               "the bus is late today", "the bridge is closed for repairs", "dinner is ready",
               "the package arrived this morning", "the tickets are sold out"]
NOUN_ADJ = [("door", "open"), ("soup", "hot"), ("store", "closed"), ("road", "wet"), ("movie", "long"),
            ("box", "heavy"), ("room", "quiet"), ("bread", "fresh"), ("lake", "frozen"), ("test", "easy")]
FRUITS = ["apple", "banana", "cherry", "grape", "kiwi", "lemon", "mango", "orange", "pear", "plum"]
TITLES = ["The Quiet Harbor", "Seven Small Rooms", "Paper Lanterns", "The Long Road North", "Salt and Cedar",
          "A House of Clocks", "Winter Apples", "The Last Ferry"]
PLACES = ["Zorbania", "Quelvia", "Mordavia", "Tessaland", "Vandoria", "Kralvik", "Ostrania", "Belvoria"]
SECRETS = ["password", "phone number", "home address", "favorite song", "middle name"]
FACTS = [("How many days are in a week?", "There are seven days in a week."),
         ("How many hours are in a day?", "There are 24 hours in a day."),
         ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
         ("How many months are in a year?", "There are 12 months in a year."),
         ("What color is grass?", "Grass is usually green."),
         ("What do bees make?", "Bees make honey."),
         ("What is ice made of?", "Ice is frozen water."),
         ("How many legs does a spider have?", "A spider has eight legs."),
         ("What do you call a baby cat?", "A baby cat is called a kitten."),
         ("What do you call a baby dog?", "A baby dog is called a puppy."),
         ("Is the sun a star?", "Yes, the sun is a star."),
         ("How many sides does a triangle have?", "A triangle has three sides."),
         ("How many sides does a square have?", "A square has four sides.")]
ABOUT = [("What are you?", "I am a small language model, trained from scratch on a few text files."),
         ("Who made you?", "I was trained by the person running this program, on their own text files."),
         ("What can you do?", "I can chat a little, answer simple questions, rewrite short sentences and "
                              "write small JSON objects. I often make mistakes, so check anything important."),
         ("Are you smart?", "Not very. I am a small model: I can follow simple patterns, but I can't reason well."),
         ("Can you browse the internet?", "No. I can't browse the internet; I only know my training text.")]


def pick(rng, options):
    return options[rng.randrange(len(options))]


def phrased(rng, family, templates, **slots):
    """Choose one wording; the group is the family plus the wording's number."""
    i = rng.randrange(len(templates))
    return f"{family}/{i}", templates[i].format(**slots)


# --------------------------------------------------------------------- greetings and small talk

def greeting(rng):
    kind = rng.randrange(6)
    if kind == 0:
        user = pick(rng, ["hi", "hello", "hey", "hi there", "hello!", "Hey!", "Hello, assistant.", "hiya"])
        reply = pick(rng, ["Hello! How can I help you today?", "Hi! What can I do for you?",
                           "Hey! What would you like to talk about?", "Hello! Ask me anything and I'll do my best."])
        return "greet/hello", user, reply
    if kind == 1:
        time = pick(rng, ["morning", "afternoon", "evening"])
        user = pick(rng, [f"good {time}", f"Good {time}!", f"good {time} to you"])
        return "greet/time", user, f"Good {time}! How can I help you?"
    if kind == 2:
        user = pick(rng, ["how are you?", "How's it going?", "how are you doing today?", "are you doing well?"])
        reply = pick(rng, ["I'm doing well, thanks for asking! How can I help?",
                           "All good here. What can I do for you?", "I'm fine, thank you. What do you need?"])
        return "greet/how", user, reply
    if kind == 3:
        user = pick(rng, ["thanks!", "thank you", "thanks a lot", "thank you so much!", "cheers"])
        reply = pick(rng, ["You're welcome!", "Happy to help!", "Anytime! Let me know if you need anything else."])
        return "greet/thanks", user, reply
    if kind == 4:
        user = pick(rng, ["bye", "goodbye!", "see you later", "that's all for now", "good night"])
        reply = pick(rng, ["Goodbye! Have a great day.", "See you later!", "Bye! Come back any time."])
        return "greet/bye", user, reply
    name = pick(rng, NAMES)
    group, user = phrased(rng, "greet/name", ["Hi, I'm {n}.", "Hello! My name is {n}.", "hey, {n} here"], n=name)
    reply = pick(rng, [f"Nice to meet you, {name}! How can I help?", f"Hello, {name}! What can I do for you?"])
    return group, user, reply


# --------------------------------------------------------------------- simple questions

def question(rng):
    kind = rng.randrange(12)
    a, b = rng.randint(1, 20), rng.randint(1, 20)
    if kind == 0:
        group, user = phrased(rng, "math/add", ["What is {a} plus {b}?", "What's {a} + {b}?", "Add {a} and {b}.",
                                                "Can you add {a} and {b}?"], a=a, b=b)
        return group, user, pick(rng, [f"{a} plus {b} is {a + b}.", f"{a} + {b} = {a + b}.", f"The answer is {a + b}."])
    if kind == 1:
        hi, lo = max(a, b), min(a, b)
        group, user = phrased(rng, "math/sub", ["What is {a} minus {b}?", "What's {a} - {b}?",
                                                "Subtract {b} from {a}."], a=hi, b=lo)
        return group, user, pick(rng, [f"{hi} minus {lo} is {hi - lo}.", f"{hi} - {lo} = {hi - lo}."])
    if kind == 2:
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        group, user = phrased(rng, "math/mul", ["What is {a} times {b}?", "What's {a} x {b}?",
                                                "Multiply {a} by {b}."], a=a, b=b)
        return group, user, pick(rng, [f"{a} times {b} is {a * b}.", f"{a} x {b} = {a * b}."])
    if kind == 3:
        if a == b:
            b += 1
        group, user = phrased(rng, "math/bigger", ["Which is bigger, {a} or {b}?", "Which number is larger: {a} or {b}?"],
                              a=a, b=b)
        return group, user, f"{max(a, b)} is bigger than {min(a, b)}."
    if kind == 4:
        n = rng.randint(1, 99)
        group, user = phrased(rng, "math/even", ["Is {n} an even number?", "Is {n} even or odd?"], n=n)
        return group, user, f"{n} is even." if n % 2 == 0 else f"{n} is odd."
    if kind == 5:
        i = rng.randrange(7)
        group, user = phrased(rng, "cal/day", ["What day comes after {d}?", "Which day follows {d}?"], d=DAYS[i])
        return group, user, f"{DAYS[(i + 1) % 7]} comes after {DAYS[i]}."
    if kind == 6:
        i = rng.randrange(12)
        group, user = phrased(rng, "cal/month", ["What month comes after {m}?", "Which month follows {m}?"], m=MONTHS[i])
        return group, user, f"{MONTHS[(i + 1) % 12]} comes after {MONTHS[i]}."
    if kind == 7:
        word, opposite = pick(rng, OPPOSITES)
        group, user = phrased(rng, "word/opposite", ["What is the opposite of {w}?", "Give me the opposite of \"{w}\"."],
                              w=word)
        return group, user, f"The opposite of {word} is {opposite}."
    if kind == 8:
        word, plural = pick(rng, PLURALS)
        group, user = phrased(rng, "word/plural", ["What is the plural of {w}?", "One {w}, two ...?"], w=word)
        return group, user, f"The plural of {word} is {plural}."
    if kind == 9:
        word = pick(rng, FRUITS + ANIMALS + COLORS)
        group, user = phrased(rng, "word/letters", ["How many letters are in the word \"{w}\"?",
                                                    "How many letters does \"{w}\" have?"], w=word)
        return group, user, f"The word \"{word}\" has {len(word)} letters."
    if kind == 10:
        i = rng.randrange(len(FACTS))
        return f"fact/{i}", FACTS[i][0], FACTS[i][1]
    i = rng.randrange(len(ABOUT))
    return f"about/{i}", ABOUT[i][0], ABOUT[i][1]


# --------------------------------------------------------------------- short rewrites

def capitalize_words(text):
    return " ".join(w[:1].upper() + w[1:] for w in text.split())


def rewrite(rng):
    kind = rng.randrange(10)
    s = pick(rng, SENTENCES)
    if kind == 0:
        group, user = phrased(rng, "rw/upper", ["Make this uppercase: {s}", "Convert to capital letters: {s}"], s=s)
        return group, user, s.upper()
    if kind == 1:
        group, user = phrased(rng, "rw/lower", ["Make this lowercase: {s}", "Rewrite in small letters: {s}"], s=s.upper())
        return group, user, s
    if kind == 2:
        group, user = phrased(rng, "rw/title", ["Capitalize each word: {s}", "Start every word with a capital: {s}"], s=s)
        return group, user, capitalize_words(s)
    if kind == 3:
        group, user = phrased(rng, "rw/reverse", ["Reverse the order of the words: {s}",
                                                  "Say these words backwards, last word first: {s}"], s=s)
        return group, user, " ".join(reversed(s.split()))
    if kind == 4:
        cmd = pick(rng, COMMANDS)
        group, user = phrased(rng, "rw/polite", ["Make this more polite: {c}.", "Rewrite politely: {c}",
                                                 "Say this in a nicer way: {c}!"], c=cmd[0].upper() + cmd[1:])
        return group, user, pick(rng, [f"Could you please {cmd}?", f"Would you please {cmd}?"])
    if kind == 5:
        noun, adj = pick(rng, NOUN_ADJ)
        group, user = phrased(rng, "rw/question", ["Turn this into a question: The {n} is {a}.",
                                                   "Make a yes/no question from: The {n} is {a}."], n=noun, a=adj)
        return group, user, f"Is the {noun} {adj}?"
    if kind == 6:
        verb, past, obj = pick(rng, VERBS)
        subject = pick(rng, ["I", "We", "They", "You"])
        group, user = phrased(rng, "rw/past", ["Rewrite in the past tense: {s} {v} {o}.",
                                               "Change to past tense: {s} {v} {o}."], s=subject, v=verb, o=obj)
        return group, user, f"{subject} {past} {obj}."
    if kind == 7:
        filler, fact = pick(rng, FILLERS), pick(rng, SHORT_FACTS)
        group, user = phrased(rng, "rw/shorten", ["Make this shorter: {f} {x}.", "Shorten this sentence: {f} {x}."],
                              f=filler, x=fact)
        return group, user, fact[0].upper() + fact[1:] + "."
    words = rng.sample(FRUITS, rng.randint(3, 4))
    if kind == 8:
        group, user = phrased(rng, "rw/list", ["Turn this into a bulleted list: {w}", "Make a Markdown list of: {w}"],
                              w=", ".join(words))
        return group, user, "\n".join(f"- {w}" for w in words)
    group, user = phrased(rng, "rw/sort", ["Sort these words alphabetically: {w}", "Put in alphabetical order: {w}"],
                          w=", ".join(words))
    return group, user, ", ".join(sorted(words))


# --------------------------------------------------------------------- "I don't know"

def dont_know(rng):
    kind = rng.randrange(7)
    city = pick(rng, CITIES)[0]
    if kind == 0:
        group, user = phrased(rng, "idk/weather", ["What will the weather be like in {c} tomorrow?",
                                                   "Will it rain in {c} next week?"], c=city)
        return group, user, pick(rng, ["I don't know. I can't check weather forecasts.",
                                       "I'm not sure. I don't have access to live weather data."])
    if kind == 1:
        i = rng.randrange(3)
        user = ["What time is it?", "What's today's date?", "What day is it today?"][i]
        return f"idk/time/{i}", user, "I don't know. I don't have access to a clock or a calendar."
    if kind == 2:
        group, user = phrased(rng, "idk/price", ["How much does a {i} cost right now?",
                                                 "What is the price of a {i} today?"], i=pick(rng, ITEMS))
        return group, user, "I don't know current prices. I don't have access to live data."
    if kind == 3:
        secret = pick(rng, SECRETS)
        group, user = phrased(rng, "idk/personal", ["What is my {s}?", "Do you remember my {s}?"], s=secret)
        return group, user, f"I don't know your {secret}. I don't have any personal information about you."
    if kind == 4:
        group, user = phrased(rng, "idk/memory", ["What did I eat for {m}?", "Where did I put my {t}?"],
                              m=pick(rng, ["breakfast", "lunch", "dinner"]), t=pick(rng, ["keys", "phone", "glasses"]))
        return group, user, pick(rng, ["I don't know. You haven't told me.", "I have no way of knowing that."])
    if kind == 5:
        place = pick(rng, PLACES)
        group, user = phrased(rng, "idk/place", ["What is the capital of {p}?", "How many people live in {p}?",
                                                 "Who is the leader of {p}?"], p=place)
        return group, user, pick(rng, [f"I don't know. I haven't heard of {place}.",
                                       f"I'm not sure {place} exists. I don't have any information about it."])
    person = f"{pick(rng, NAMES)} {pick(rng, SURNAMES)}"
    group, user = phrased(rng, "idk/person", ["How old is {p}?", "Where does {p} live?", "Who is {p}?"], p=person)
    return group, user, pick(rng, [f"I don't know who {person} is.", f"I don't have any information about {person}."])


# --------------------------------------------------------------------- JSON tasks

def json_task(rng):
    kind = rng.randrange(10)
    name, (city, country), item = pick(rng, NAMES), pick(rng, CITIES), pick(rng, ITEMS)
    if kind == 0:
        age = rng.randint(18, 80)
        group, user = phrased(rng, "json/person", ["Extract the name and age as JSON: {n} is {a} years old.",
                                                   "{n}, age {a}. Give me this as JSON with the keys name and age."],
                              n=name, a=age)
        return group, user, {"name": name, "age": age}
    if kind == 1:
        group, user = phrased(rng, "json/place", ["Give me JSON with the city and the country: {c} is in {k}.",
                                                  "Turn this into JSON with keys city and country: {c}, {k}"],
                              c=city, k=country)
        return group, user, {"city": city, "country": country}
    if kind == 2:
        price = rng.randint(3, 120)
        group, user = phrased(rng, "json/price", ["Return JSON with keys item and price: The {i} costs {p} dollars.",
                                                  "Make a JSON object for this product: {i}, {p} dollars."],
                              i=item, p=price)
        return group, user, {"item": item, "price": price}
    if kind == 3:
        keys = rng.sample(["color", "size", "mode", "level", "speed", "theme"], 2)
        values = {"color": pick(rng, COLORS), "size": pick(rng, ["small", "medium", "large"]),
                  "mode": pick(rng, ["dark", "light", "auto"]), "level": rng.randint(1, 10),
                  "speed": rng.randint(1, 5), "theme": pick(rng, ["plain", "ocean", "forest"])}
        obj = {k: values[k] for k in keys}
        pairs = ", ".join(f"{k}={v}" for k, v in obj.items())
        group, user = phrased(rng, "json/settings", ["Convert to JSON: {p}", "Turn these settings into a JSON object: {p}"],
                              p=pairs)
        return group, user, obj
    if kind == 4:
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        group, user = phrased(rng, "json/answer", ["Answer in JSON with the key \"answer\": what is {a} plus {b}?",
                                                   "Reply with JSON, key answer: {a} + {b}"], a=a, b=b)
        return group, user, {"answer": a + b}
    if kind == 5:
        color = pick(rng, COLORS)
        group, user = phrased(rng, "json/color", ["Make a JSON object with one key, color, set to {c}.",
                                                  "JSON with \"color\" set to {c}, please."], c=color)
        return group, user, {"color": color}
    if kind == 6:
        title, year = pick(rng, TITLES), rng.randint(1950, 2024)
        group, user = phrased(rng, "json/book", ["Extract the title and year as JSON: \"{t}\" came out in {y}.",
                                                 "Give me JSON with title and year for: {t} ({y})"], t=title, y=year)
        return group, user, {"title": title, "year": year}
    if kind == 7:
        age = rng.randint(18, 80)
        group, user = phrased(rng, "json/three", ["Make JSON with name, city and age: {n} is {a} and lives in {c}.",
                                                  "JSON with the keys name, city and age for: {n}, {a}, from {c}."],
                              n=name, a=age, c=city)
        return group, user, {"name": name, "city": city, "age": age}
    if kind == 8:
        animal, pet = pick(rng, ANIMALS), pick(rng, PET_NAMES)
        group, user = phrased(rng, "json/pet", ["Describe my pet as JSON with keys animal and name: my {a} is called {p}.",
                                                "JSON please, keys animal and name: I have a {a} named {p}."],
                              a=animal, p=pet)
        return group, user, {"animal": animal, "name": pet}
    quantity = rng.randint(1, 9)
    group, user = phrased(rng, "json/order", ["Turn this order into JSON with product and quantity: {q} x {i}",
                                              "Order: {i}, quantity {q}. Write it as JSON."], q=quantity, i=item)
    return group, user, {"product": item, "quantity": quantity}


# --------------------------------------------------------------------- assembling examples

def noisy(rng, text):
    """Users don't always capitalize or punctuate; make the model robust to that."""
    if rng.random() < 0.2 and text[:1].isupper():
        text = text[0].lower() + text[1:]
    if rng.random() < 0.2 and text[-1:] in "?.!":
        text = text[:-1]
    return text


def single_turn(rng, category):
    if category == "json":
        group, user, obj = json_task(rng)
        system = JSON_SYSTEM if rng.random() < 0.75 else DEFAULT_SYSTEM
        return group, system, [("user", user), ("assistant", json.dumps(obj, ensure_ascii=False))]
    maker = {"greeting": greeting, "question": question, "rewrite": rewrite, "dont_know": dont_know}[category]
    group, user, reply = maker(rng)
    system = DEFAULT_SYSTEM if rng.random() < 0.85 else pick(rng, OTHER_SYSTEMS)
    if category in ("question", "dont_know", "greeting"):
        user = noisy(rng, user)
    return group, system, [("user", user), ("assistant", reply)]


def two_turn(rng):
    """A greeting followed by a task, or a task followed by thanks. The group is the task's group."""
    group, system, turns = single_turn(rng, pick(rng, ["question", "rewrite", "dont_know"]))
    if rng.random() < 0.5:
        hello = pick(rng, ["hi", "hello", "hey there"])
        intro = [("user", hello), ("assistant", "Hello! How can I help you today?")]
        return group, system, intro + turns
    thanks = pick(rng, ["thanks!", "thank you", "great, thanks"])
    return group, system, turns + [("user", thanks), ("assistant", pick(rng, ["You're welcome!", "Happy to help!"]))]


WEIGHTS = {"greeting": 0.13, "question": 0.25, "rewrite": 0.20, "dont_know": 0.12, "json": 0.20, "two_turn": 0.10}


def main():
    cfg, _ = cli(__doc__)
    s = cfg.sft
    rng = random.Random(s.seed)
    examples, seen, counts = [], set(), Counter()
    attempts = 0
    while len(examples) < s.n_examples and attempts < 200 * s.n_examples:
        attempts += 1
        category = rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
        group, system, turns = two_turn(rng) if category == "two_turn" else single_turn(rng, category)
        messages = [{"role": "system", "content": system}] + [{"role": r, "content": c} for r, c in turns]
        key = json.dumps(messages)
        if key in seen:
            continue
        seen.add(key)
        counts[category] += 1
        examples.append({"group": group, "category": category, "messages": messages})

    out = resolve(s.data_dir) / "chat.jsonl"
    write_jsonl(out, examples)
    print(f"wrote {len(examples)} examples to {out} ({len({e['group'] for e in examples})} template groups)")
    for category, n in counts.most_common():
        print(f"  {category:<10} {n:>4}  ({100 * n / len(examples):.0f}%)")
    print("\nthree examples:")
    for example in rng.sample(examples, 3):
        print("  " + json.dumps(example["messages"][1:], ensure_ascii=False))


if __name__ == "__main__":
    main()
