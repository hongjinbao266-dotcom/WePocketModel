# WePM Receipt Auditor

`receipt-auditor` is a small, air-gapped expense-review Agent built with WePocketModel. It turns receipt images and a local policy file into an evidence-first review report. A bounded state machine chooses whether to retrieve more evidence, verify a duplicate, or request human review. The demo keeps one WePM checkpoint resident and uses its three capability families in one workflow:

- **Generation** extracts merchant, date, amount, currency, category and a short source quote.
- **Embedding** retrieves similar historical receipts and flags likely duplicates.
- **Decision** returns typed `pass`, `review` or `reject` probabilities.

The duplicate detector uses a hybrid score that combines dense similarity, lexical overlap, merchant equality, amount equality and date proximity. The Agent records every route and stops after a fixed step budget.

A deterministic policy layer validates required fields and amount limits before a result is shown. This keeps the reasons inspectable and leaves the final financial decision with a human reviewer.

![Receipt Auditor workbench](docs/workbench-preview.png)

## Run the reproducible preview

The preview uses six synthetic receipts and a deterministic backend. It needs Python 3.10+ and Pillow only. It does not download a model or call a network service.

```bash
python -m pip install -r demos/receipt-auditor/requirements.txt
python demos/receipt-auditor/app.py preview --output /tmp/receipt-report.html
# open /tmp/receipt-report.html
```

The command also writes `/tmp/receipt-report.json` and `/tmp/receipt-report.csv`. Expected examples include a duplicate `review` result for the two Shenzhen Bay coffee receipts, a `reject` result for the office receipt above the policy limit, and a `review` result for the receipt with a missing date.

Run the deterministic evaluation to inspect the routing and retrieval metrics:

```bash
python demos/receipt-auditor/scripts/evaluate.py
```

The bundled six-case fixture reports status accuracy, duplicate Recall@3 and the number of Agent steps per receipt. The evaluator is intentionally small and can be extended with a larger labeled fixture set.

To inspect the retrieval design, compare the hybrid score with single-signal and metadata-only baselines:

```bash
python demos/receipt-auditor/scripts/retrieval_ablation.py
```

The report uses the same duplicate threshold and labels for every mode, so it exposes both duplicate Recall@3 and false alerts on non-duplicate receipts. The bundled fixture is a smoke test, so larger labeled data is needed to claim a difference between scoring modes.

For a real checkpoint evaluation, keep one model resident and record field exact-match, valid normalized JSON rate, status accuracy, duplicate Recall@3, latency and peak GPU allocation:

```bash
python demos/receipt-auditor/scripts/real_evaluate.py \
  --model checkpoints/local-2b --device cuda:0 \
  --output /tmp/receipt-real-evaluation.json
```

## Run with WePocketModel

Download a local WePM checkpoint using the repository's normal inference setup, then run the same pipeline with a resident Transformers runtime. The 2B checkpoint is a practical starting point on an NVIDIA GPU with at least 8 GB of VRAM.

```bash
python -m pip install -r inference/requirements.txt
hf download tencent/WePocketModel1.0-2B --local-dir checkpoints/local-2b
python demos/receipt-auditor/app.py audit \
  --model checkpoints/local-2b --device cuda:0 \
  --image demos/receipt-auditor/sample_receipts/receipt_01_meal.png \
  --image demos/receipt-auditor/sample_receipts/receipt_04_office_over_limit.png \
  --output /tmp/receipt-report.html
```

The adapter in `wepm_backend.py` keeps the vision encoder and language backbone resident while the pipeline calls `embed`, `generate` and `decide`. The demo does not commit model weights, private receipts or generated artifacts.

I also spot-checked the real local 2B checkpoint on Linux x86_64 with an NVIDIA GTX 1080 Ti and CUDA 11.8. The first synthetic meal receipt produced valid normalized JSON and a `pass` decision with a 0.9447 model probability. This machine falls back to the Torch attention implementation because the optional fast-path libraries are unavailable, so the real inference path is much slower than the deterministic preview.

After regenerating the fixtures with a CJK-capable font, a six-receipt run on the same 2B checkpoint reached 1.0 status accuracy, 0.9667 field micro-accuracy, 1.0 duplicate Recall@3 and a 6.7472 GiB peak PyTorch allocation. Mean end-to-end time was 202.6 seconds per receipt, including the first-run history warm-up. These are synthetic-fixture measurements and do not establish general accuracy.

## Pipeline

```text
receipt image
    │
    ├─ WePM Generate → normalized receipt JSON + source quote
    ├─ policy validator → field, currency and amount findings
    ├─ WePM Embed → historical receipt candidates
    └─ WePM Decision → pass / review / reject probabilities
                         │
                         └─ bounded Agent route → HTML, JSON and CSV report
```

## Evaluation plan

The bundled synthetic manifest is intentionally small so the workflow is easy to reproduce. The evaluation scripts report field exact-match, duplicate Recall@K, valid JSON rate, status accuracy, end-to-end latency and peak GPU memory. Preview results exercise the full pipeline without hiding errors behind a model call.

## Data and licensing

The six receipt images are synthetic and were generated by `scripts/generate_samples.py`. They contain no personal or proprietary information and are distributed with this demo under the repository's Apache-2.0 license. The demo is an assistive review workflow and does not submit expenses or make an automatic reimbursement decision.
