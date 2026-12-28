# relflow-battlebots

The [relflow](https://github.com/relflow/relflow) models in
[RelArena](https://github.com/PriorLabs/relarena), which finds them through its
`relarena.models` entry point.

| Model | Extra |
| --- | --- |
| `relflow-2026-11-04` | `november` |
| `relflow-2026-11-30` | `november` |
| `relflow-2026-12-31`, or `relflow-latest` | `december` |

It needs Python 3.12. The two extras take different releases of relflow, so an environment
has one or the other. A GPU is recommended.

```bash
pip install relarena "relflow-battlebots[december]"
relarena --model relflow-2026-12-31 --datasets rel-f1 --tasks driver-top3 --output top3.csv
```

Licensed under Apache-2.0. The November models were first published in RelArena's
repository, under the same license.
