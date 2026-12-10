# موديل عمرو الصغير — a tiny Arabic language model, built from scratch

A character-level Transformer language model, written from scratch in NumPy.
No pretrained weights, no API calls, no PyTorch/TensorFlow: the forward pass, the
backward pass and the Adam optimizer are all in `train.py`, and the gradients are
checked against numerical differentiation (`python3 train.py gradcheck`).

* **Parameters:** 415,872
* **Architecture:** 2 Transformer blocks, 128 wide, 4 attention heads, 64-character context, tied input/output embeddings, GELU MLP (512), pre-LayerNorm
* **Vocabulary:** 85 Arabic characters (letters, diacritics, punctuation, digits)
* **Data:** 66,647 Arabic sentences from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR), ~1.6M characters
* **Held-out loss:** 1.96 nats/character on the last 2% of that stream, which the model never trains on
* **Trained on:** one CPU core, no GPU

Trained from a random init on one CPU core: 2,439 steps, then continued for another
1,200 steps at a lower learning rate (`val_log.jsonl` has the held-out loss every 100
steps). Held-out loss went 2.03 -> 1.99 -> 1.96. The samples got cleaner, but it still
breaks inside sentences; that is a capacity limit, not a data limit.

It is a **text completer**, not an assistant. It continues Arabic text one
character at a time. It does not follow instructions, answer questions, or know
facts. With 0.4M parameters it has learned Arabic letter statistics, word
shapes and short sentence patterns; it has not learned meaning.

## Files

| file | what it is |
|---|---|
| `train.py` | the model, the hand-written gradients, Adam, checkpointing, sampling, and the self-training loop |
| `export_web.py` | turns a checkpoint into `docs/model.bin` + `docs/model.json` |
| `docs/engine.js` | the same forward pass in plain JavaScript, for the browser |
| `docs/index.html` | the chat page (RTL Arabic, mobile first) |
| `samples.txt` | output at step 0 / 350 / 1010 / 1670 |
| `loss_curve.png` | the training loss |
| `loop_log.md` | the self-training loop, round by round |

## Train it

```bash
# 1. data: Tatoeba Arabic sentences (free, CC BY 2.0 FR)
curl -L -o ara_sentences.tsv.bz2 https://downloads.tatoeba.org/exports/per_language/ara/ara_sentences.tsv.bz2
bunzip2 -kf ara_sentences.tsv.bz2

python3 train.py prep                 # build vocab + token stream
python3 train.py gradcheck            # verify the hand-written gradients
python3 train.py train --minutes 10   # train (resumable, checkpoints every chunk)
python3 train.py sample --ckpt ckpt_01670.npz --prompt "أنا" --n 200
```

`train.py train` resumes from the newest `ckpt_*.npz`, so you can stop it and
start it again. More data or a GPU is the same command with a bigger
`--minutes`.

## The self-training loop

```bash
python3 train.py loop --max-rounds 6 --max-minutes 8 --patience 2
```

Each round: start from the best checkpoint, train a block of steps, measure
**held-out loss** on 2% of the corpus the model never trained on, and keep the
result only if held-out loss actually improved. If it did not, the round is
thrown away and the learning rate is halved. Two rounds with no improvement
ends the loop. Every round is appended to `loop_log.md` and `loop_log.jsonl`,
and `loop_state.json` makes the loop resumable. Caps on rounds, wall-clock time
and steps per round are all command-line flags.

This is honest hill-climbing on hyperparameters and checkpoint selection, not
self-aware improvement: it cannot invent new data or new capacity, so it
plateaus. That plateau is the point where more compute, not more rounds, is
what helps.

## Run the chat

```bash
python3 export_web.py --ckpt ckpt_01670.npz     # writes docs/model.bin + model.json
cd docs && python3 -m http.server 8000           # then open http://localhost:8000
```

The page needs to be served over http (the browser will not `fetch` the weights
from a `file://` page). Everything runs in the browser: no server, no API, no
cost.
