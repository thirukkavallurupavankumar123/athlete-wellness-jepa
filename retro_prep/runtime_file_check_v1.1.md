# Secondary codex runtime: 12,120 → 12,119 files (pre-step 0b)

Read-only investigation, 2026-10-14. Nothing was restored or changed.

**Runtime root:** `C:\Users\GCET\.cache\codex-runtimes\codex-primary-runtime\dependencies\python`

## Can the missing file be named? No.

The v1.2 record (`confirmation_prep/post_env_tree_v1.2.json`, 2026-10-10T10:00:47Z) stores only the file count (12,120) and a SHA-256 of the full `path|size|mtime_ns` listing. It holds no file names, so the missing path cannot be recovered from it. No other record lists the runtime's files, and no cached wheels of the old package versions were found in the pip, uv or `~/.cache` caches.

## What can be established

1. **The whole runtime was re-installed by the codex desktop runtime manager on 2026-10-14**, not by this project.
   - All 12,119 current files have a creation time of 07:26:14Z.
   - 1,187 directories were modified at about 04:34Z.
   - This is before this phase's pre-snapshot (`retro_prep/pre_env_tree.json`, 08:15:23Z). Pre and post env trees of this phase are identical.
2. **Distribution changes vs the v1.2 lock** (`confirmation_prep/env_lock/main_codex_runtime.json`, 33 distributions both times):
   - tzdata 2026.4 → 2026.5
   - pypdfium2 5.13.0 → 5.14.0
   - artifact-tool-v2 2.8.89 → 2.8.94
   - pdfminer.six: metadata name normalized to `pdfminer-six`
   - Python is still 3.12.14 (same build string). numpy, pandas and all other distributions have unchanged versions.

   The net −1 file therefore comes from the re-install. It most plausibly lies in the file sets of the three version-changed packages (tzdata zone files being the usual source of count changes), but this is inference, not proof.
3. **Current RECORD inconsistencies** (files listed in a dist-info RECORD but absent now; whether they were absent at v1.2 cannot be known):
   - `Scripts\pip.exe`, `Scripts\pip3.exe`, `Scripts\pip3.12.exe` (pip 26.2.1)
   - `Lib\site-packages\setuptools\_vendor\bin\wheel` (wheel 0.46.3)

## Does .venv-mlp import it?

`.venv-mlp` is a venv on this runtime: `home` = the runtime, `include-system-site-packages = true`. Its standard library, DLLs and `python312.dll` come from the runtime.

Importing the complete Phase-2 code path (confirmation harness, `synth_v0.locked_test`, `run_calendar_baselines`, `synth_v1.stage2`, all of `retro/`) loads:
- 231 modules from the runtime stdlib/DLLs;
- from the runtime's site-packages: `numpy`, `pandas`, `dateutil`, `six`, `typing_extensions`, `_cyutility`, `_distutils_hack`.

**None of the version-changed packages (tzdata, pypdfium2, pdfminer, artifact_tool_v2) is imported.** None of the four RECORD-missing files is importable code that the venv uses. The locked versions (python 3.12.14, torch 2.8.0+cpu, numpy 2.3.5, pandas 3.0.1) are enforced at run time by `confirmation.inference.runtime()`. Phase 2a's 1e-6 reproduction of every V0 metric tests the numerical equivalence end to end.
