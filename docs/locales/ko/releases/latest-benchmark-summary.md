# 검증된 최신 벤치마크 요약

<div align="center">
  <img width="280" alt="Truthound 아이콘 배너" src="../../assets/Truthound_icon_banner.png" />
</div>

> Truthound 3.0을 고정 실행기에서 Great Expectations(GX)와 비교했습니다. 공개 릴리스 산출물에 포함된 모든 비교 워크로드에서 검출 결과가 일치했고, Truthound의 실행 시간이 더 짧았습니다.

## 검증 상태

아래 산출물은 고정된 환경에서 릴리스 검증을 통과했습니다. 공식 성능 비교에는 이 측정값을 사용합니다.

- 벤치마크 모음: `release-ga`
- 통과 여부: `yes`
- 공식 벤치마크 산출물 상태: `ready`

<!--
FACT-CHECK LOCK, 2026-07-01:
This file is the public summary of the release artifact set. Do not infer that
the repository-local .truthound/benchmarks/artifacts directory contains every raw
observation referenced here; local working copies can contain only a subset.
-->

## 원본 산출물

- [release-ga.json](https://github.com/seadonggyun4/truthound/releases/download/v3.0.0/release-ga.json)
- [release-ga.md](https://github.com/seadonggyun4/truthound/releases/download/v3.0.0/release-ga.md)
- [release-ga.html](https://github.com/seadonggyun4/truthound/releases/download/v3.0.0/release-ga.html)
- [env-manifest.json](https://github.com/seadonggyun4/truthound/releases/download/v3.0.0/env-manifest.json)

## 비교 워크로드

| 워크로드 | Truthound 예열 후 실행 시간(초) | GX 예열 후 실행 시간(초) | 속도 향상 | GX 대비 메모리 사용률 | 검출 결과 일치 |
| --- | ---: | ---: | ---: | ---: | --- |
| local-mixed-core-suite | 0.028240 | 0.075232 | 2.66x | 44.29% | 통과 |
| local-null | 0.016487 | 0.024964 | 1.51x | 43.62% | 통과 |
| local-range | 0.002470 | 0.013219 | 5.35x | 43.84% | 통과 |
| local-schema | 0.001479 | 0.017303 | 11.70x | 35.88% | 통과 |
| local-unique | 0.002023 | 0.013785 | 6.81x | 42.28% | 통과 |
| sqlite-null | 0.007370 | 0.032909 | 4.47x | 48.16% | 통과 |
| sqlite-range | 0.006053 | 0.022355 | 3.69x | 43.80% | 통과 |
| sqlite-unique | 0.002066 | 0.015655 | 7.58x | 42.12% | 통과 |

## 검증 항목별 결과

- [PASS] `local-mixed-core-suite:truthound:correctness`: 검출 3건, 예상 3건.
- [PASS] `local-mixed-core-suite:gx:correctness`: 검출 3건, 예상 3건.
- [PASS] `local-mixed-core-suite:issue-parity`: Truthound 3건, GX 3건 검출.
- [PASS] `local-mixed-core-suite:local-speedup`: GX 대비 속도 2.66배(목표 1.50배).
- [PASS] `local-mixed-core-suite:local-memory-ratio`: GX 대비 Truthound의 상주 메모리(RSS) 사용률 44.29%(상한 60%).
- [PASS] `local-null:truthound:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-null:gx:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-null:issue-parity`: Truthound 1건, GX 1건 검출.
- [PASS] `local-null:local-speedup`: GX 대비 속도 1.51배(목표 1.50배).
- [PASS] `local-null:local-memory-ratio`: GX 대비 Truthound의 상주 메모리(RSS) 사용률 43.62%(상한 60%).
- [PASS] `local-range:truthound:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-range:gx:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-range:issue-parity`: Truthound 1건, GX 1건 검출.
- [PASS] `local-range:local-speedup`: GX 대비 속도 5.35배(목표 1.50배).
- [PASS] `local-range:local-memory-ratio`: GX 대비 Truthound의 상주 메모리(RSS) 사용률 43.84%(상한 60%).
- [PASS] `local-schema:truthound:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-schema:gx:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-schema:issue-parity`: Truthound 1건, GX 1건 검출.
- [PASS] `local-schema:local-speedup`: GX 대비 속도 11.70배(목표 1.50배).
- [PASS] `local-schema:local-memory-ratio`: GX 대비 Truthound의 상주 메모리(RSS) 사용률 35.88%(상한 60%).
- [PASS] `local-unique:truthound:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-unique:gx:correctness`: 검출 1건, 예상 1건.
- [PASS] `local-unique:issue-parity`: Truthound 1건, GX 1건 검출.
- [PASS] `local-unique:local-speedup`: GX 대비 속도 6.81배(목표 1.50배).
- [PASS] `local-unique:local-memory-ratio`: GX 대비 Truthound의 상주 메모리(RSS) 사용률 42.28%(상한 60%).
- [PASS] `sqlite-null:truthound:correctness`: 검출 1건, 예상 1건.
- [PASS] `sqlite-null:gx:correctness`: 검출 1건, 예상 1건.
- [PASS] `sqlite-null:issue-parity`: Truthound 1건, GX 1건 검출.
- [PASS] `sqlite-null:sql-speedup`: GX 대비 속도 4.47배(하한 1.00배, 목표 1.20배).
- [PASS] `sqlite-range:truthound:correctness`: 검출 1건, 예상 1건.
- [PASS] `sqlite-range:gx:correctness`: 검출 1건, 예상 1건.
- [PASS] `sqlite-range:issue-parity`: Truthound 1건, GX 1건 검출.
- [PASS] `sqlite-range:sql-speedup`: GX 대비 속도 3.69배(하한 1.00배, 목표 1.20배).
- [PASS] `sqlite-unique:truthound:correctness`: 검출 1건, 예상 1건.
- [PASS] `sqlite-unique:gx:correctness`: 검출 1건, 예상 1건.
- [PASS] `sqlite-unique:issue-parity`: Truthound 1건, GX 1건 검출.
- [PASS] `sqlite-unique:sql-speedup`: GX 대비 속도 7.58배(하한 1.00배, 목표 1.20배).
- [PASS] `release-ga:runner-policy`: 릴리스를 판정하려면 `self-hosted,benchmark-fixed` 레이블이 있는 고정 자체 호스팅 실행기와 `TRUTHOUND_BENCHMARK_RELEASE_VERDICT=true` 설정이 필요합니다.
- [PASS] `release-ga:runner-metadata`: 릴리스 산출물에 CPU 모델, 논리 코어 수, RAM, Python 부 버전, 저장장치 종류가 기록되어야 합니다.
- [PASS] `release-ga:framework-selector`: release-ga 벤치마크에서 Truthound와 GX를 모두 실행해야 합니다.
- [PASS] `release-ga:backend-filter`: release-ga 벤치마크에서 백엔드 필터 없이 로컬과 SQLite 워크로드를 모두 실행해야 합니다.
- [PASS] `release-ga:catalog-size`: release-ga 벤치마크에는 저장소에서 관리하는 1등급 워크로드가 정확히 8개 있어야 합니다.

## 관련 문서

- [성능과 벤치마크](../guides/performance.md)
- [벤치마크 측정 방법](../guides/benchmark-methodology.md)
- [Great Expectations 비교](../guides/gx-parity.md)
