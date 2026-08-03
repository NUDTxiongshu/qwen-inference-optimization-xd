# EXP-072: build metadata repair

- Date: 2026-07-10
- Risk level: environment validation
- Scope: `setup.py` packaging metadata only; no inference, kernel, scheduler,
  model, API, or benchmark-path change.

## Motivation

EXP-071 established that a clean wheel rebuild is a hard gate before any new
service baseline or optimization validation. The original build stopped during
`egg_info`, so this experiment isolates and repairs that prerequisite.

## Evidence Before The Repair

- `git describe`, `git status -uno`, and `setuptools_scm.get_version()` time
  out in this checkout, while `git rev-parse` succeeds.
- `setuptools_scm` file discovery invokes `git archive HEAD`; that command also
  times out. This explains why the previous `SOURCES.txt` was not updated.
- `VLLM_VERSION_OVERRIDE` additionally reached a local `get_version()` helper
  instead of `setuptools_scm.get_version()`, raising `TypeError` for its
  `write_to=` argument.

## Change

- Alias the imported setuptools-scm function as `scm_get_version` and use that
  alias only for the two `write_to=` call sites. The existing ROCm-specific
  `get_version()` helper remains unchanged.
- The build invocation uses only temporary `/tmp` tooling: a Git wrapper that
  rejects `git archive` so setuptools falls back to normal manifest discovery,
  and `VLLM_VERSION_OVERRIDE=0.18.1+das.dtk2604` for deterministic build
  metadata. Neither item is a runtime setting.

## Gates

1. `bdist_wheel` must complete successfully.
2. The produced wheel must be force-installed, then verified from `/tmp` rather
   than the source tree.
3. Only after those gates may the clean default service baseline and controlled
   decode replay attribution trace begin.

## Build Attempt and Stop Point

Command:

```bash
PATH=/tmp/vllm-git-wrapper:$PATH \
VLLM_VERSION_OVERRIDE=0.18.1+das.dtk2604 \
timeout 1800s python setup.py bdist_wheel
```

- The version override reached the intended setuptools-scm function after the
  alias repair.
- The temporary wrapper caused setuptools-scm to reject the blocking
  `git archive` enumeration and fall back to the normal manifest path.
- The build then completed manifest generation and CMake configuration, and
  reached wheel staging. CMake emitted only the existing `libunwind.so.8`
  RPATH warnings.
- The process remained in NFS I/O while copying staged package files and hit
  the explicit 1,800 second timeout before it produced a new wheel.

Log:

```text
.codex/competition-guides/experiments/validation-logs/
EXP-072-build-metadata-repair-20260710/build.log
```

## Conclusion

- The `scm_get_version` alias fixes a real deterministic metadata error, and
  the temporary wrapper bypasses the Git-object traversal timeout.
- A reliable full wheel rebuild remains unresolved because source-to-wheel
  staging is too slow on the current NFS mount. Do not install the old wheel,
  start a service, or run throughput/accuracy until a new wheel exists.
- The next environment task is to build from a local, complete source mirror
  or otherwise eliminate the NFS per-file staging delay, then repeat the three
  gates above. The decode metadata candidate remains profiling-only until that
  build gate is cleared.

## Local-Mirror Recovery

The follow-up recovery copied the current source (including the alias repair)
once to `/tmp/vllm_cscc-buildsrc`, excluding `.git`, previous build artifacts,
and caches. That local copy contained 4,317 source files and had no Git
metadata, so setuptools did not attempt the blocking Git traversal or NFS wheel
staging.

```bash
cd /tmp/vllm_cscc-buildsrc
VLLM_VERSION_OVERRIDE=0.18.1+das.dtk2604 python setup.py bdist_wheel
python -m pip install --force-reinstall \
  dist/vllm-0.18.1+das.dtk2604-cp310-cp310-linux_x86_64.whl --no-deps
```

- Local build: succeeded in 710.9 seconds.
- Wheel: `vllm-0.18.1+das.dtk2604-cp310-cp310-linux_x86_64.whl`,
  56,894,818 bytes, timestamp `2026-07-10T21:58:12Z`.
- From `/tmp`, `vllm`, `vllm._C`, and `vllm._rocm_C` all imported from
  `/usr/local/lib/python3.10/dist-packages/`.

The clean-wheel gate is now passed. The local mirror and the temporary Git
wrapper are build-recovery tools only; they are not service runtime settings.
