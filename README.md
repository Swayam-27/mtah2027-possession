# Who has the ball? Possession detection for FC Barcelona tracking data

Team **Chandal Chowkdi**'s Round 1 entry to [More than a Hack 2027](https://landing.mobileworldcapital.com/more-than-a-hack-2027),
a football analytics hackathon by Mobile World Capital Barcelona, Barça Innovation Hub and Metrica Sports.

**Result: 32nd of 759 entries (top 5%), spellF1 0.636** (organisers' baseline: 0.243).

## The problem

For every frame of Barcelona vs Athletic Club (199,319 frames), say who has the ball:

| Label | Meaning |
|---|---|
| `H` | Barcelona in possession |
| `A` | Athletic Club in possession |
| `D` | Ball out of play |
| `X` | Not part of play (before kickoff, half time, after the match) |

The catch: the tracking loses the ball on about 41% of the frames, and the score rewards getting
whole possessions right, so a single flickering label is costly.

## How it works

1. **Practice data.** We take 74 public matches (DFL Bundesliga, Metrica, PFF 2022 World Cup) and
   damage their tracking on purpose so it looks like the competition data. This gives us an honest
   test set, since there was no leaderboard.
2. **Features.** For every frame: where the ball is (when it is seen), how long it has been
   missing, and each team's shape (how high, wide and compact it plays, and whether it is moving
   forward).
3. **Model.** Twelve temporal convolutional networks read each half as a sequence, with about
   40 seconds of context around every frame, and their predictions are averaged.
4. **Decoding.** A Viterbi decoder turns the probabilities into clean possessions with no flicker.

| Method (held-out practice matches) | spellF1 |
|---|---|
| Organisers' baseline | 0.32 |
| Hand-written rules | 0.46 |
| Neural network | 0.69 |
| + team-shape features | 0.74 |
| + more training data and longer training | **0.78** |

Full details are in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

## Run it

You need Python 3.10 and the competition data bundle (it is not included in this repo).

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt       # macOS / Linux
```

Unpack the data so that `official/data/tactical/` exists (or pass `--data <path>`), then run:

```
python scripts/run_round1.py --out "outputs/Chandal Chowkdi.csv"
```

This writes the 199,319-row submission in about 90 seconds. The same
data and pinned packages give the same file on every machine.

To retrain the model, see [`kaggle/README.md`](kaggle/README.md).

## Project layout

| Path | What's inside |
|---|---|
| `possession/` | Data loaders, features, rule engine, model and decoder |
| `scripts/` | Entry points: run, train, evaluate |
| `models/` | Trained models used for the submission |
| `docs/` | Technical write-up |
| `kaggle/` | GPU training notebooks |

## Team

Swayam Prajapati, Viranshul Panchal, Arya Patel and Yagnik Trivedi.

Data from the organisers and the open DFL / Sportec (CC-BY 4.0), Metrica sample and PFF FC
World Cup 2022 datasets. The organisers' scoring code in `possession/vendor/` is MIT licensed.
