# About this build

This documentation was built on **2026-12-23 18:30 UTC** from commit cd14b3f on branch master, for **vd 0.2.40** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | cd14b3fb4954f60382a31fc3cb2ac068d7346227 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/vd             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/vd                                                                     |
| Run          | 51407050043                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | cd14b3fb4954f60382a31fc3cb2ac068d7346227 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #006d6b                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.2.40, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/vd && cd vd
git checkout cd14b3fb4954f60382a31fc3cb2ac068d7346227
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
