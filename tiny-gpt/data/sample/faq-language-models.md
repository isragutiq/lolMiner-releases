# FAQ: How a Tiny Language Model Learns

Short answers to questions people ask when they train their first model.

## What is a token?

A token is a piece of text: a word, part of a word, a single character or a byte. The tokenizer
splits text into tokens and gives each one a number. The model only ever sees those numbers.

## What does the model actually learn?

It learns to predict the next token. Given "The cat sat on the", it gives a probability to every
token in the vocabulary, and training pushes up the probability of the token that really came
next. Everything else, such as grammar and style, is learned as a side effect of that one task.

## What is the loss?

The loss measures how surprised the model is by the real next token. A loss of 0 would mean it is
always certain and always right. At the start, with 8000 tokens to choose from, the loss is close
to ln(8000), which is about 9.

## What is perplexity?

Perplexity is the exponential of the loss. A perplexity of 20 means the model is, on average, as
unsure as if it were choosing between 20 equally likely tokens.

## Why keep a validation set?

The training loss only tells you how well the model knows the text it has already seen. The
validation loss, measured on text it never trains on, tells you whether it has learned something
general. When the training loss keeps falling but the validation loss starts rising, the model is
memorizing.

## How much text do I need?

More than you think. A model with 17 million parameters can memorize a few megabytes of text
almost word for word. With tens or hundreds of megabytes, it is forced to learn patterns instead.

## Can a small model answer questions?

It can imitate the style of answers it has seen. It cannot reliably know facts or reason through a
problem. Treat its answers as a demonstration of what the training text looked like, not as truth.

## Why does it repeat itself?

Repetition is the easiest way to produce likely-looking text. Sampling settings help: a moderate
temperature, top-k or top-p sampling, and a mild repetition penalty.
