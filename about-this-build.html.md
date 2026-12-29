# About this build

This documentation was built on **2026-12-29 19:28 UTC** from commit 81c3e31 on branch master, for **vd 0.2.43** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.43) is ahead of the latest release on PyPI (0.2.42): these docs describe unreleased code.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 81c3e312112361522dc8c988a9baf1ec649e7ea4 |
| Branch              | master                                   |
| Tags at this commit | 0.2.43                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/vd             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/vd                                                                     |
| Run          | 52596331912                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | ac3c6f3fedeb24a94e7c9a48db306ea50eeddb2b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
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

Latest release: 0.2.42, older than the documented version (0.2.43).

## Reproduce

```bash
git clone https://github.com/i2mint/vd && cd vd
git checkout 81c3e312112361522dc8c988a9baf1ec649e7ea4
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
