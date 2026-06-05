# Honours Project — Fed-CMA

**Federated Clustering and Matched Averaging for Personalised Intra-Vehicular
Network Intrusion Detection**

Louis Agnese — University of Technology Sydney
Supervisor: Dr. Xu Wang
IEEE TrustCom 2025 (Workshop)

---

## What this is

Fed-CMA is a federated learning framework aimed at the situation that breaks
plain FedAvg: clients with genuinely different data distributions and threat
exposures. The two ideas it combines are:

1. **Context-aware clustering of clients.** Instead of training a single global
   model, clients are grouped by a weighted similarity over three signals — the
   direction of their model updates, the shape of their label distribution, and
   domain metadata that describes who they are (device type and botnet exposure
   for IoT, region / vehicle / attack profile for in-vehicle networks).

2. **Configurable intra-cluster aggregation.** Within each cluster the server
   can run either plain FedAvg or neuron-matched averaging in the FedMA sense
   (Wang et al., 2020), which permutes hidden units / channels of the client
   models before averaging so that semantically equivalent units line up.

The framework was developed and evaluated for intrusion detection (CAN bus
attacks on vehicles, IoT botnet traffic), with CIFAR-10 used as a standard
benchmark that lets the contributions be ablated cleanly.

## Repository layout

```
scripts/
    preprocess_nbaiot.py    # Flattens the N-BaIoT directory tree into one CSV
    run_carhacking.py       # Fed-CMA on the Car Hacking CAN bus dataset (LSTM)
    run_nbaiot.py           # Fed-CMA on N-BaIoT (MLP)
    run_cifar10.py          # Fed-CMA on CIFAR-10 (CNN) — used for ablations
data/                       # Place raw datasets here (not committed)
results/                    # Output directory created by the runs
```

## Main components

A short tour of where each piece of the paper lives in the code, in case you
want to read it before running it:

- **The per-client model.** Defined at the top of each `run_*.py`:
  `IDS_LSTM` (Car Hacking) is a stacked 2-layer LSTM that consumes 20-step
  sequences of CAN frames and predicts a binary attack flag;
  `IoT_MLP` (N-BaIoT) is a 3-layer fully-connected network over the 115
  pre-computed N-BaIoT statistical features;
  `CIFAR_CNN` is a small VGG-style CNN. All three are deliberately small so
  the communication-cost comparisons in the paper are fair.

- **Client partitioning.** For Car Hacking, clients receive disjoint sets of
  CAN Arbitration IDs (one client per ECU group). For N-BaIoT, the default is
  the natural device split — nine real IoT devices = nine FL clients — with
  alternatives for a Dirichlet(α) partition over attack labels and an
  attack-type partition that puts each client on a single attack family.
  For CIFAR-10, a Dirichlet(α) partition over the ten classes.

- **The three similarity signals.** `calculate_s_model` projects the
  per-client model updates through a PCA basis fitted on those updates and
  takes pairwise cosine similarity; `calculate_s_data` is one minus the
  Jensen-Shannon divergence between label histograms; `calculate_s_context`
  is dataset-specific: indicator + Jaccard combinations over device
  category, botnet family, attack subtype (N-BaIoT) or region, vehicle
  type, attack exposure (Car Hacking), or a cosine similarity of class
  distributions (CIFAR-10).

- **Clustering.** Agglomerative clustering with `metric='precomputed'`
  takes the combined similarity matrix and produces a hard assignment.
  Re-clustering runs every `RECLUSTERING_INTERVAL` rounds; in the CIFAR
  script there is also a stability check that only moves a client when its
  similarity to the proposed cluster is meaningfully higher than to its
  current one.

- **Matched averaging.** `intra_cluster_fedma_lstm` (Car Hacking) handles
  the LSTM case — the four gate matrices that PyTorch packs into one
  tensor have to be matched as one stacked block, and the
  hidden-to-hidden weight has to be permuted on both rows and columns
  (the constraint in Equation 6 of the FedMA paper). The propagation of
  permutations across stacked layers is also implemented there.
  `intra_cluster_fedma_mlp` (N-BaIoT) is the simpler FC case, and
  `intra_cluster_fedma_cnn` (CIFAR-10) handles the channel-wise version
  for convolutional layers plus the expansion of the channel permutation
  into spatial blocks when entering the first FC layer.

- **Schedules and cold start.** In `run_cifar10.py`, `get_scheduled_weights`
  implements the linear and cosine schedules over the similarity weights
  (α, β, γ) used by the C3 ablation, and the `init_mode` flag selects the
  cold-start strategy for the very first clustering step (C2 ablation).

## Datasets

### Car Hacking (CAN bus IDS)

Distributed CAN traffic captured from a Kia Soul with four attack types
injected (Flooding, Fuzzing, Replay, Spoofing). Source:
*Kang et al., "Car Hacking: Attack & Defense Challenge, 2020."*

Place the preprocessed feature CSV at the project root as
`preprocessed_paper_features_can_data.csv` (or change `PREPROCESSED_DATA_FILE`
near the top of `run_carhacking.py`).

### N-BaIoT (IoT botnet detection)

Nine commercial IoT devices observed under Mirai and Gafgyt (Bashlite) botnet
attacks. UCI ML Repository — *N-BaIoT*.

```bash
# Extract the UCI download into data/nbaiot/, then:
python scripts/preprocess_nbaiot.py \
    --data_dir data/nbaiot/ \
    --output data/nbaiot_processed.csv
```

### CIFAR-10

Downloaded automatically by torchvision on first run.

## Running the experiments

The headline comparison on each dataset:

```bash
# CIFAR-10, 20 clients, moderate non-IID, FedAvg vs Fed-CMA back to back
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --rounds 200 --mode both

# Car Hacking, default config (20 and 50 clients, FedAvg vs Fed-CMA)
python scripts/run_carhacking.py

# N-BaIoT, natural 9-device partition + a 20-client Dirichlet partition
python scripts/run_nbaiot.py --data data/nbaiot_processed.csv --partition device --clients 9
python scripts/run_nbaiot.py --data data/nbaiot_processed.csv --partition dirichlet --alpha 0.5 --clients 20
```

The CIFAR script exposes the three paper ablations:

```bash
# C1 — matched averaging vs naive averaging within clusters
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --mode FCMA --agg_mode fedma
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --mode FCMA --agg_mode fedavg

# C2 — cold-start clustering strategy
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --mode FCMA --init_mode context
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --mode FCMA --init_mode random
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --mode FCMA --init_mode model

# C3 — similarity-weight schedule
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --mode FCMA --schedule linear
python scripts/run_cifar10.py --clients 20 --alpha 0.5 --mode FCMA --schedule cosine
```

Each run drops convergence curves, a summary file, and (where applicable) a
confusion matrix into a timestamped folder under the working directory.

## Headline results

| Dataset                           | Method      | Personalised Acc | F1     |
|-----------------------------------|-------------|------------------|--------|
| N-BaIoT (9 devices, natural)      | FedAvg      | 95.72%           | 0.976  |
| N-BaIoT (9 devices, natural)      | **Fed-CMA** | **98.26%**       | **0.991** |
| N-BaIoT (20 clients, Dirichlet)   | FedAvg      | 93.86%           | 0.949  |
| N-BaIoT (20 clients, Dirichlet)   | **Fed-CMA** | **100.00%**      | **1.000** |
| CIFAR-10 (20 clients, α = 0.5)    | FedAvg      | 87.34%           | —      |
| CIFAR-10 (20 clients, α = 0.5)    | Clustered + FedAvg | **92.51%**| —      |
| CIFAR-10 (20 clients, α = 0.5)    | Fed-CMA (FedMA) | 91.12%       | —      |
| Car Hacking (20 clients)          | FedAvg      | 96.39%           | 0.605  |
| Car Hacking (20 clients)          | **Fed-CMA** | **96.78%**       | **0.614** |

A couple of practical notes on these numbers:

- The N-BaIoT 20-client Dirichlet result reaching 100% is genuine but reflects
  the dataset more than the framework — IoT botnet traffic has very distinctive
  statistical signatures per device type, so once clustering separates the
  attack-heavy clients from the benign-heavy ones, both groups become
  near-trivial classification problems.
- The Car Hacking margin (+0.4%) is small because partitioning by CAN ID gives
  clients with broadly similar attack distributions, which limits how much
  clustering can help. The framework still wins, but this is the harder setting.

## Requirements

Python 3.8+, PyTorch 1.12+, a CUDA-capable GPU is recommended for the
LSTM/CNN runs (the MLP runs are fine on CPU).

```bash
pip install -r requirements.txt
```

## Citation

```bibtex
@inproceedings{agnese2025fedcma,
    title     = {Federated Clustering and Matched Averaging for Personalized
                 Intra-Vehicular Network Intrusion Detection},
    author    = {Agnese, Louis},
    booktitle = {IEEE TrustCom 2025 Workshop},
    year      = {2025}
}
```

## License

MIT. See `LICENSE`.
