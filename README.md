# Data-Curation-Framework

# Data Curation Framework for Industrial Alarm Logs

Code accompanying the paper

> S. Aghaei, I.-R. Solovastru, B. Tekin, G. Princz.
> **Preparing Industrial Alarm Logs for Predictive Maintenance: A Configurable Curation Framework.**

Alarm and machine state logs recorded by programmable logic controllers (PLCs) are widely
available but heterogeneous, asynchronous and noisy. This framework separates **data curation**
from predictive-maintenance (PdM) modeling: it standardizes timestamps, filters alarms, aligns
them with machine states, and produces **event-based** and **window-based** datasets that can be
passed to any downstream model. All parameters are set by domain experts through a
Streamlit user interface.

> **Data availability.** The plant data used in the paper (aluminum forming, Neuman Aluminium,
> 29 days) are confidential and not included. The code supports reuse of the procedure,
> not the reproduction of the reported numbers.

---

## Framework overview

```
 Alarm logs ─┐
             ├─► Timestamp           ─► Alarm filtering          ─► Temporal alignment ─┬─► Event-based dataset   Event(H)
 Machine  ───┘   standardization        message · duration ·                            └─► Window-based dataset  Window(L, H)
 state records                          precision/recall
                       ▲                         ▲                          ▲
                       └──────────── expert-guided parameter configuration (UI) ─────────┘
                                   d_min, p_min, r_min, Δ  ·  L, H, D_min
```


## Repository structure

```
Data-Curation-Framework/
├── streamlit_code/
│   ├── app.py                 # home page: upload alarm and machine state files
│   ├── additional_feat.py     # UI helpers (method explanations, table colouring)
│   └── pages/
│       ├── filtering.py       # alarm filtering + entropy reduction
│       └── preprocessing.py   # temporal alignment: Event(H), Window(L, H) + evaluation
├── structured_code/           # curation logic (no user interface)
│   ├── preprocessing.py       # timestamp standardization, alarm type, state per alarm
│   ├── eventbased_pre.py      # shared temporal axis, event- and window-based datasets
│   ├── filters.py             # message, duration, precision/recall filters
│   ├── pipeline.py            # alarm→fault metrics pipeline used by the filtering page
│   ├── link_fault.py          # links alarms to the fault events they precede
│   ├── metrics.py             # precision and recall per alarm type
│   ├── evaluation.py          # entropy, alignment (matching) and orphan rate
│   ├── config.py              # parameter sets used in the evaluation
│   ├── iterate_files.py       # batch preprocessing and evaluation of many files
│   └── ...                    # further analysis modules (not required by the app)
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
```

## Running the user interface

```bash
cd streamlit_code
python -m streamlit run app.py
```


## Input data

**Alarm log** (one row per alarm event):

| Column | Content |
|---|---|
| `startTimestamp`, `endTimestamp` | activation and deactivation time |
| `startEventId` | identifier of the activation |
| `machineId` | machine identifier |
| `msg` | `alarm id \| message type \| … \| … \| text`, message type = warning, information or fault |

**Machine state records** (one row per state change):

| Column | Content |
|---|---|
| `stateTimeStamp` | time of the state change |
| `productive` | running (`True`) / non-running (`False`) |
| `state` | state name |
| `machineId`, `eventId` | machine and event identifiers |

## Parameters

| Symbol | Meaning | Set on page |
|---|---|---|
| d_min | minimum alarm duration (s) | Filtering |
| Δ | interval before a fault in which an alarm activation counts (min) | Filtering |
| p_min, r_min | minimum precision and recall of an alarm type | Filtering |
| L | look-back window (min) | Preprocessing (Window) |
| H | forecasting horizon (min) | Preprocessing |
| D_min | minimum duration of the target state (min) | Preprocessing |

## Representations

**Event(H)** – one row per alarm. The target is the machine state after the horizon H:
among the states that start in (t, t + H], the latest one lasting at least D_min is used,
otherwise the longest one. If no state starts in the horizon, the target of the previous alarm
is kept. The order of and the time between alarms are preserved.

**Window(L, H)** – the timeline is divided into consecutive look-back windows of length L ending
at t. All alarms of a window share one target, determined from the states that start in
[t, t + H] with the same D_min rule. If no state starts in the horizon, the state active at the
end of the window is used.




## Contact

Sareh Aghaei – sareh.aghaei@tuwien.ac.at
Faculty of Mechanical and Industrial Engineering, TU Wien
