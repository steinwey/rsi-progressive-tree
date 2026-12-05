# Third-Party Upstreams & Adaptation Boundaries

Pinned upstream commits are recorded in [`upstreams.lock.json`](upstreams.lock.json).

## Pinned Upstreams

| Upstream | License | Usage & Location |
|---|---|---|
| [Qwen-Applications/Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill) | Apache-2.0 | Vendored at `vendor/Trace2Skill-upstream` (commit `3d0b52a140f002a512930252b613c49048f7d5ac`). Directly imports `ReActAgent`, `CombinedParallelSkillEvolver` (MAP/REDUCE/APPLY), data structures, parsers, and prompt templates. |
| [google-research/reasoning-bank](https://github.com/google-research/reasoning-bank) | Apache-2.0 | Resolved via `RSI_DEPENDENCY_ROOT/vendor/reasoning-bank/third_party/src` (commit `ed80611788292ea739f1effd31f16c53823b8a0d`). Provides the mini-SWE-agent execution loop, Docker environment, and SWE-bench solver prompt configuration. |
| [Aiden0526/EvoArena](https://github.com/Aiden0526/EvoArena) | Upstream license | Commit `17983e68eeaa26e78575566836aa679ea6b6bf80`. Supplies SWE-Chain-Evo milestone tasks and cached Docker images; reference patches are never exposed as skill or memory inputs. |
| [SWE-bench/SWE-bench](https://github.com/SWE-bench/SWE-bench) | MIT | Commit `02e7a74ffd0b707aab73d203fe87bdc7c76afc8e`. Invoked through the pinned evaluation harness to run formal repository tests and read grading reports without altering test grading logic. |
| [harbor-framework/harbor](https://github.com/harbor-framework/harbor) | Apache-2.0 | Commit `357c5e74020fc0890d69fb3a7db610896b9ce57d`. Imports task environments and `Verifier` for Terminal-Bench evaluation support. |
| [anthropics/skills](https://github.com/anthropics/skills) | See `skills/skill-creator/LICENSE.txt` | Official `quick_validate.py` retained verbatim under `skills/skill-creator/scripts/quick_validate.py`; source commit and SHA256 are recorded in `skills/skill-creator/upstream.json`. |

Additional third-party tokenizer notices (including DeepSeek-V4.1-Flash checkpoint tokenizer and `tiktoken` `o200k_base` vocabulary hashes) are documented in [`docs/tokenizer-NOTICE.txt`](docs/tokenizer-NOTICE.txt).

## SWE Adaptation Layer & Patch Policy

- `rsi/skills/trace2skill/` provides model transport/usage bridging, software-repository analysis prompts, five-route formal supervision adaptation, isolated Docker diagnostic tools, and document editing boundaries.
- Upstream SpreadsheetBench CLIs and spreadsheet golden evaluators are **not** executed, and reference patches are never passed to analyzers or editors. Failure analysis relies solely on formal assertions, archived trajectories, and isolated diagnostic containers.
- Exactly one minimal compatibility patch is applied to `vendor/Trace2Skill-upstream`: forwarding the caller's parse-failure log directory into `SkillEvolver` so runtime failures do not create `parse_failures/` in the repository root. The patch is saved at `vendor/Trace2Skill-upstream/rsi-patches/log-location.patch` and verified via SHA256 in `vendor/Trace2Skill-upstream/rsi-source-manifest.json` on startup.
- Integrating pinned upstream runtimes for SWE-bench / SWE-Chain-Evo does not constitute an exact reproduction of the upstream papers' original benchmark scores and makes no prior claim of performance gains.
