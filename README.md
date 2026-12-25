# Turbofan engine health monitoring

Three questions about a jet engine that is wearing out: is something wrong, which part is it, and how
many flights are left?

![Two engines followed from early life to failure](results/one_engine.png)

Two of the 50 FD004 engines held out from training. On the left is the one with the median life. On the right
is the one predicted worst: its sensors drift, jump back and drift again, and the prediction follows them. That
jump is in NASA's data, and it is rare.

The data is NASA's C-MAPSS set. It is simulated, not recorded on real aircraft. Each row is one cycle,
which means one flight, with 21 sensor readings. The training engines run until they fail. The test
engines stop at some point before that.

## Results

| Question | Result | Simple alternative | Keep in mind |
|---|---|---|---|
| Is something wrong? | 593 of 709 engines got an alarm 30 to 125 cycles before failure | Ringing the alarm for every engine at the same age: 223 of 709 | 77 engines got less than 30 cycles or no alarm, all in FD003 and FD004. 39 got it with more than 125 cycles left. Nobody recorded when damage began, so I can't call those false |
| Which part? | At failure the engines form two groups. At the alarm, one sensor already pointed to the right group for 327 of 348 engines. The other 21 were undecided | Picking the closest group: 203 of 348, and it missed every fan fault | NASA doesn't say which engine has which fault. This is agreement with groups I made, not accuracy |
| How many cycles are left? | Typical error (RMSE) 13.9 to 25.0 cycles on 707 test engines | Engine age only: 33.3 to 49.8 | 150 of those engines had more than 125 cycles left, which the model can't predict |

The first two rows are cross-validated on the training engines: every engine was judged with settings
that came from other engines. The third row is NASA's test set.

### How many cycles are left?

One prediction per test engine, at its last recorded cycle. RMSE in cycles, lower is better. The LSTM
column is the average of five training runs.

| Data | Flight conditions | Possible faults | Test engines | Age only | Linear | SVR | LSTM |
|---|---|---|---|---|---|---|---|
| FD001 | 1 | compressor | 100 | 33.3 | 16.0 | 13.9 | 15.1 |
| FD002 | 6 | compressor | 259 | 40.3 | 27.0 | 23.5 | 24.6 |
| FD003 | 1 | compressor, fan | 100 | 38.1 | 18.4 | 14.0 | 14.2 |
| FD004 | 6 | compressor, fan | 248 | 49.8 | 28.7 | 25.0 | 25.1 |

![True and predicted cycles left for every test engine](results/predictions.png)

The neural network was not needed here. The support vector machine (SVR) had the lowest error on all four sets, but
on FD003 and FD004 the gap to the neural network (LSTM) is only about 0.2 cycles. NASA's own score punishes late
predictions more, and there the LSTM did better on FD003 (367 against 417). It was a small LSTM with a
limited search, so I would not conclude anything about LSTMs in general.

Far from failure, the model only knows "not soon". It never learns values above 125 cycles, because a
healthy engine looks the same at 150 and at 250. That is most of the error on FD002 and FD004. For
engines with at most 125 cycles left, the error is 12.6 to 13.7 on all four sets.

Each prediction comes with an 80% range. It held for 598 of 707 engines (85%). It is at most 13 to 16 cycles
wide when the prediction is below 50, and 96 to 160 cycles wide when it is above 100.

### Which part is it?

![Agreement with the groups at failure, for two rules](results/diagnosis.png)

FD003 and FD004 mix two faults. At failure the engines fall into two clear groups, and one sensor tells them
apart: the bypass ratio goes up in one group and down in the other. FD001 and FD002 only have compressor
faults, and there it goes up, so I call that group "compressor". The names are my inference, not something
NASA states.

On FD001 and FD002 the rule said compressor for 332 of 360 engines, undecided for 28 and fan for none. So it
behaves the same way on other engines. It doesn't prove the names, since "always compressor" would score 360.

Telling the prediction model which fault was called did not help. Even the group that is only known at failure
helped by less than 0.1 cycles.

## What I got wrong first

This started as coursework, and I redid it from scratch. Points 1 and 2 are from the coursework, 3 and 4 from the
redo.

1. The coursework version scored every window of every engine, with true and predicted values capped at 125. Scored
   that way, this SVR gets 11.3, 12.6, 10.0 and 12.2. One prediction per engine against the real values
   gives 13.9, 23.5, 14.0 and 25.0. Same model, more honest scoring.
2. It also split windows at random, which puts the same engine on both sides. On FD001 the validation error then
   drops from 12.3 to 10.0 without a better model. On the other sets it drops by 0.7 to 2.1.
3. My first check of the diagnosis could not fail. I assigned young engines to the closest group and tested that on
   FD001. It passed, because that rule calls every young engine "compressor". Now the direction of the bypass ratio
   decides, and a small change counts as undecided.
4. My first error ranges came only from engines with at most 150 cycles left. They would have missed almost every
   engine beyond that.

## How it works

1. Detect: each reading is scaled for its flight condition, then compared with the engine's own first 30 cycles. The
   alarm needs five cycles in a row above a limit. The limit allows at most 5% early alarms on the engines it was
   set on.
2. Diagnose: has the bypass ratio moved up, down, or too little to say?
3. Predict: the last 60 cycles become a level and a slope per sensor. The SVR turns them into cycles left. The
   range comes from its errors on engines it had not seen.

I fixed the settings before scoring the test engines, and this code scored them once. I had already seen
results on the same test set in the coursework version, so it was not a blind test. All numbers are in
[`results/`](results).

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python download.py                 # 12 MB from NASA, not included here
python run.py validate             # detect, diagnose and predict on the training engines
python run.py test --again         # score the test engines
python run.py figures
pytest                             # made-up engines, no download needed
```

On a laptop with an RTX 5050, `test` takes about 5 minutes. `validate` takes about 7 with one process per data
set (`--only FD001` and so on). Tested with Python 3.12, NumPy 2.2, pandas 2.3, scikit-learn 1.8 and a
development build of PyTorch 2.12. The LSTM numbers can move a little on other hardware.

| File | What it does |
|---|---|
| `engine_health/data.py` | loads the files, scales per flight condition, cuts windows |
| `engine_health/detect.py` | drift from the engine's own normal, and the alarm |
| `engine_health/diagnose.py` | the groups at failure, and the two rules |
| `engine_health/prognose.py` | the prediction models |
| `engine_health/evaluate.py` | cross-validation and the test score |
| `engine_health/metrics.py` | RMSE, MAE and NASA's score |
| `engine_health/figures.py` | the three pictures |

## Limits

- The engines are simulated. Nothing here shows that it works on a real one.
- I picked the bypass ratio after looking at the training engines, so its agreement is probably a bit
  optimistic.
- Every training engine fails. A real fleet is mostly healthy, and the alarm limit would have to be set again.
- An LSTM that counts late predictions double had a lower error than the plain one near failure on the training
  engines, but a higher error on all four test sets.

## Data

Saxena, Goebel, Simon and Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure
Simulation", PHM08, 2008. Downloaded from [data.nasa.gov](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
The code is under the [MIT licence](LICENSE).
