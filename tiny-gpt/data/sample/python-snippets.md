# Small Python Snippets

Pieces of code I keep coming back to. Each one is short enough to understand at a glance.

## Reading a file line by line

```python
with open("notes.txt", encoding="utf-8") as f:
    for number, line in enumerate(f, start=1):
        if line.strip():
            print(number, line.rstrip())
```

Always pass `encoding="utf-8"`. Without it, the default depends on the operating system.

## Counting words

```python
from collections import Counter

def top_words(text, n=5):
    words = text.lower().split()
    return Counter(words).most_common(n)

print(top_words("the cat and the dog and the bird"))
# [('the', 3), ('and', 2), ('cat', 1), ('dog', 1), ('bird', 1)]
```

## Saving settings as JSON

```python
import json

settings = {"theme": "dark", "font_size": 14, "autosave": True}

with open("settings.json", "w", encoding="utf-8") as f:
    json.dump(settings, f, indent=2)

with open("settings.json", encoding="utf-8") as f:
    loaded = json.load(f)

assert loaded == settings
```

The file on disk looks like this:

```json
{
  "theme": "dark",
  "font_size": 14,
  "autosave": true
}
```

## A tiny command-line tool

```python
import argparse

parser = argparse.ArgumentParser(description="Repeat a word.")
parser.add_argument("word")
parser.add_argument("--times", type=int, default=3)
args = parser.parse_args()

for _ in range(args.times):
    print(args.word)
```

## Timing a piece of code

```python
import time

start = time.perf_counter()
total = sum(i * i for i in range(1_000_000))
elapsed = time.perf_counter() - start
print(f"sum={total} took {elapsed:.3f} s")
```

## Habits that help

- Name things after what they mean, not what type they are: `prices`, not `list1`.
- Keep functions short. If you need a comment to explain a block, it may want to be a function.
- Run the code often. Small steps make mistakes easy to find.
