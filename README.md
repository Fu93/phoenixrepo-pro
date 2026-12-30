# PhoenixRepo Pro

Before reviving an abandoned repository, check whether another project already solves the same problem. PhoenixRepo Pro shows the proposed verdict, its source quotation, competing tools and a replay of the decision.

[Recorded cases](pro/examples/) · [Failure analysis](docs/SCORED_RUN_AUDIT.md) · [Contribution record](docs/DISCLOSURE.md) · [Full reference and original results](docs/REFERENCE.md)

## Start with a mistake

Open the [invoice-generator record](data/replays/tharani-2006-invoice-generator-application/record.json). The judge recommended further work even though the human label required rejection. The [audit](docs/SCORED_RUN_AUDIT.md) explains where comparable products appeared in the evidence and why they failed to block the recommendation.

| October v3 audit | Result |
|---|---:|
| Verdict within the human label's acceptable set | 10/16 |
| False passes among required rejections | 4/5 |
| Over-refusals among remaining cases | 1/11 |

These figures describe a single historical run on a selected [audit set](data/eval/gate1_labels.json). One more case fell outside its acceptable set without becoming an outright refusal. [Verify the numbers from the recorded traces](tests/docs/test_recorded_results.py).

## How it works

```mermaid
flowchart LR
    A[Public repository] --> B[Identify the problem]
    B --> C[Find alternatives]
    C --> D[Check the quoted text]
    D --> E[Verdict and reasons]
    E --> F[Replay for human review]
```

A matching quotation shows where a claim came from. It cannot establish that the search found every relevant competitor. Treat a candidate as a prompt for review.

## Try it locally

Use Python 3.12 and leave provider keys unset for demo mode. Start with **SelfDB** and compare it with the invoice case. The [example catalogue](tests/pro/test_examples.py) distinguishes four November recordings from three older cases.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/docs/test_recorded_results.py tests/pro/test_examples.py
python main.py
```

Open [localhost](http://127.0.0.1:8000/). The recorded examples need no paid model calls. A fresh judgement requires provider configuration.

## Contribution

Hao En Fu built the solo project with AI coding assistance. The original PhoenixRepo supplied the judge, quotation checks and October evaluations. The SLAY HACKS edition added the review interface, hosted provider, spending controls, caching and trace viewer. The [disclosure](docs/DISCLOSURE.md) separates those changes from the earlier work.

[Architecture](docs/ARCHITECTURE.md) · [Judging guide](docs/JUDGES.md) · [Licence](LICENSE)
