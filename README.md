# PhoenixRepo Pro

Is an abandoned repository worth bringing back? Paste a public GitHub URL to see which maintained tools solve a similar problem. PhoenixRepo Pro puts the recommendation, source quotes and alternatives side by side so you can decide what to build.

[Explore seven recorded cases](pro/examples/) · [Review the evaluation](docs/SCORED_RUN_AUDIT.md) · [Architecture](docs/ARCHITECTURE.md) · [Full reference](docs/REFERENCE.md)

## Follow a decision from source to recommendation

In the [Bower replay](pro/examples/live-bower.json), the question is whether developers still need another front-end package manager. The search found **pnpm**. Follow the quoted description back to pnpm and inspect the alternatives behind the `ALREADY_EXISTS` verdict.

Try a different case with the [invoice generator](data/replays/tharani-2006-invoice-generator-application/record.json). The system recommended further work, while the human reviewer considered the problem solved. The [case analysis](docs/SCORED_RUN_AUDIT.md) shows where existing products entered the search and how the judge weighed them.

```mermaid
flowchart LR
    A[Public repository] --> B[Identify the problem]
    B --> C[Find alternatives]
    C --> D[Check the quoted text]
    D --> E[Verdict and reasons]
    E --> F[Replay for human review]
```

## Run the demo

Use Python 3.12 and leave provider keys unset to explore the recorded cases locally.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/docs/test_recorded_results.py tests/pro/test_examples.py
python main.py
```

Open [localhost](http://127.0.0.1:8000/) and select **bower/bower**. The [example catalogue](tests/pro/test_examples.py) covers four November runs and three October replays. To assess a new repository, [configure a provider](docs/REFERENCE.md).

## Evaluation

The [October audit](docs/SCORED_RUN_AUDIT.md) compares one v3 run with human judgements on [16 selected repositories](data/eval/gate1_labels.json). The [verification test](tests/docs/test_recorded_results.py) recomputes the results from the recorded decisions.

<details>
<summary>View agreement and error counts for the 16 cases</summary>

| October v3 audit | Result |
|---|---:|
| Verdict within the human label's acceptable set | 10/16 |
| False passes among required rejections | 4/5 |
| Over-refusals among remaining cases | 1/11 |

The remaining disagreement was CalendarSync. The judge returned `NEEDS_PRIOR_ART`, while the human label allowed `CANDIDATE` or `NEEDS_REVIEW`.

</details>

## What I built

I developed PhoenixRepo Pro solo with AI coding tools. For SLAY HACKS, I added the review interface, replay viewer, hosted provider, spending controls and cache to the original PhoenixRepo evaluation engine.

[Contribution history](docs/DISCLOSURE.md) · [Judging guide](docs/JUDGES.md) · [Licence](LICENSE)
