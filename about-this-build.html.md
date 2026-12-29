# About this build

This documentation was built on **2026-12-29 19:32 UTC** from commit 055f6c2 on branch master, for **vd 0.2.43** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.43) is behind the latest release on PyPI (0.2.44): `pip install vd` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 055f6c2eb21f454d94df84d83e21954de1aae3a9 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/vd             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/vd                                                                     |
| Run          | 52597067960                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 055f6c2eb21f454d94df84d83e21954de1aae3a9 (in the history of the built commit) |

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

Latest release: 0.2.44, newer than the documented version (0.2.43).

## Reproduce

```bash
git clone https://github.com/i2mint/vd && cd vd
git checkout 055f6c2eb21f454d94df84d83e21954de1aae3a9
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
