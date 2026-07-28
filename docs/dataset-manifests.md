# Dataset manifests and fingerprints

AgentBench dataset manifests are versioned research inputs. They contain no
timestamps and derive every scenario seed only from campaign, suite, profile,
case, and repeat identifiers.

## Version 1 allocation

The public manifest contains:

| Split | Profiles | Cases per profile | Total |
| --- | ---: | ---: | ---: |
| development | 3 known | 20 | 60 |
| selection | 3 known | 10 | 30 |

A privileged final manifest represents one repeat and contains:

| Suite | Profiles | Cases per profile | Total |
| --- | ---: | ---: | ---: |
| standard | 2 holdout | 25 | 50 |
| resilience | 2 holdout | 25 | 50 |

Final evaluation uses three separately fingerprinted repeats. Final manifests,
assets, profile identifiers, labels, and expected state live outside the
public repository under the isolation boundary described by ADR-0001.

Each allocation bucket targets 20% safe-abstention scenarios. Validation
accepts 18% through 22%, inclusive: a target of 20% with a tolerance of two
percentage points. The checked-in public manifest uses exactly 20%.

Every scenario records its split, visibility, profile, suite and suite
version, repeat, deterministic seed, input contract version, one-to-three-item
input, privileged expected outcome and state, safe-abstention class, and
content-addressed assets.
For a committed scenario, `expected.state.mutation_count` equals the number of
line-item rows that must be registered (one through three). A safe abstention
always expects zero business mutations.


## Canonical form and fingerprint

Canonical manifests are UTF-8 JSON with sorted object keys, two-space
indentation, scenarios ordered by identifier, assets ordered by normalized
POSIX path, and one final newline. Asset paths accept Windows or POSIX
separators at ingestion but reject absolute paths, drive prefixes, empty
components, and parent traversal.

The dataset fingerprint is SHA-256 over a domain separator, the exact
canonical manifest bytes, and every referenced asset path, size, and actual
content in canonical path order. Consequently, changing one manifest byte or
one referenced asset byte changes the fingerprint. Asset integrity validation
separately verifies each declared SHA-256.

## CLI and final-data boundary

```console
agentbench dataset build-manifest --asset-root datasets/v1/public/assets \
  --output datasets/v1/public/manifest.json
agentbench dataset validate datasets/v1/public/manifest.json \
  --asset-root datasets/v1/public/assets
agentbench dataset fingerprint datasets/v1/public/manifest.json \
  --asset-root datasets/v1/public/assets
```

These are public development commands. They fail closed when a manifest is
hidden, contains a final scenario, or mixes hidden content into a public
envelope. There is no CLI flag that bypasses this restriction. Privileged
final runners must use the explicit `allow_hidden=True` Python loading path
inside the isolated final-evaluation environment.

Public command responses contain only validation status, aggregate split and
suite counts, and fingerprints. They never render profile identifiers,
scenario labels, abstention labels, order values, or expected state.
