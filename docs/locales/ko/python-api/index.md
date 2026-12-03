# Python API 레퍼런스

**Truthound Core**의 검증 커널을 Python에서 직접 사용하는 방법을 설명합니다. 실행 결과(`ValidationRunResult`) 확인, 스키마 학습, 체크포인트 실행, 드리프트 비교, 리포터, 프로파일러, Data Docs를 다룹니다.

여기에서 다루는 코드는 `truthound` 저장소에 있습니다. 실행 환경별 어댑터 API는 [Truthound Orchestration](../orchestration/index.md), 선택형 AI 검토 기능은 [Truthound AI](../ai/index.md)를 참고하세요. 저장소 콘솔 API와 배포 방법은 Truthound Workflow 문서에서 안내합니다.

## Python API가 필요한 경우

다음 작업에 Python API를 사용할 수 있습니다.

- DataFrame, LazyFrame, 딕셔너리, SQL 데이터소스, 클라우드 데이터 웨어하우스 연결의 데이터를 검증합니다.
- 노트북, 스크립트, 서비스, 배치 작업, 애플리케이션 코드에 Truthound Core를 연결합니다.
- `ValidationRunResult`를 직접 읽어 다음 작업을 자동화하거나 실행 경로와 출력 형식을 정합니다.
- `truthound.drift`, `truthound.checkpoint`, `truthound.reporters`, `truthound.profiler` 같은 모듈을 사용합니다.

## 설치

```bash
pip install truthound
```

AI 검토 기능을 함께 쓰려면 선택 의존성을 설치합니다.

```bash
pip install truthound[ai]
```

## 빠른 시작

```python
import truthound as th
from truthound.drift import compare

# Validate data through the 3.0 kernel
run = th.check("data.csv")

# Learn a reusable baseline schema
schema = th.learn("baseline.csv")

# Scan for PII
pii_report = th.scan("customers.csv")

# Mask sensitive data
masked_df = th.mask(run.source, strategy="hash")

# Profile data
profile = th.profile("data.csv")

# Compare datasets for drift
drift = compare("baseline.csv", "current.csv")
```

## Core 3.0의 구성

Truthound 3.0의 최상위 패키지는 자주 사용하는 검증 기능을 제공합니다.

- `truthound`에서 검증 함수와 Core 결과·컨텍스트 타입을 가져옵니다.
- `th.check()`는 `ValidationRunResult`를 반환합니다.
- 고급 기능은 `truthound.drift`, `truthound.checkpoint`, `truthound.reporters` 등 기능별 네임스페이스에 있습니다.
- `truthound.ai`는 제안 컴파일, 실행 분석, 승인 이력 조회, 승인된 제안 적용을 담당합니다.
- 리포터, 체크포인트, Data Docs는 모두 Core의 표준 결과 모델을 사용합니다.
- 결과의 `render()`, `write()`, `build_docs()` 메서드는 호출 시점에 필요한 서비스를 불러옵니다.

각 함수가 어떤 입력을 받고 무엇을 반환하는지는 [핵심 함수](core-functions.md)에서 확인할 수 있습니다.

## 가져오기

기본 검증 함수와 타입은 최상위 패키지에서 가져옵니다.

```python
from truthound import (
    check,
    scan,
    mask,
    profile,
    read,
    learn,
    Schema,
    TruthoundContext,
    ValidationRunResult,
)
```

확장 기능은 각 네임스페이스에서 가져옵니다.

```python
from truthound.drift import compare
from truthound.reporters import get_reporter
from truthound.checkpoint import Checkpoint, CheckpointConfig
from truthound.profiler import profile_data
import truthound.ai as thai
```

모듈 객체가 필요하면 네임스페이스 자체를 가져옵니다.

```python
import truthound as th
import truthound.checkpoint as checkpoint
import truthound.drift as drift
```

## 권장 읽기 순서

1. [핵심 함수](core-functions.md)
2. [스키마](schema.md)
3. [검증기](validators.md)
4. [데이터소스](datasources.md)
5. [리포터](reporters.md)
6. [고급 기능](advanced.md)

처음 사용하는 경우 [빠른 시작](../getting-started/quickstart.md)으로 먼저 검증을 실행한 뒤 필요한 API를 찾아보세요.

## API 개요

### 최상위 함수와 타입

| 이름 | 설명 |
|--------|-------------|
| [`th.check()`](core-functions.md#thcheck) | 데이터를 검증하고 `ValidationRunResult` 반환 |
| [`th.learn()`](core-functions.md#thlearn) | 기준 데이터에서 스키마 학습 |
| [`th.scan()`](core-functions.md#thscan) | 개인식별정보(PII) 탐지 |
| [`th.mask()`](core-functions.md#thmask) | 민감한 값 마스킹 |
| [`th.profile()`](core-functions.md#thprofile) | 데이터 프로파일 생성 |
| [`th.read()`](core-functions.md#thread) | 입력을 Polars DataFrame으로 불러오기 |
| `ValidationRunResult` | 검증 실행의 표준 결과 |
| `TruthoundContext` | 기본 작업 공간과 산출물 관리 |

### Core와 연결된 네임스페이스

| 네임스페이스 | 설명 |
|----------|-------------|
| `truthound.drift` | `compare()`로 드리프트를 비교하고 `DriftReport` 반환 |
| `truthound.checkpoint` | 체크포인트 실행, 후속 작업, CI 연동 |
| `truthound.reporters` | 검증 결과 렌더링과 직렬화 |
| `truthound.profiler` | 프로파일링, 품질 점수 계산, 결과 비교 |
| `truthound.datadocs` | 검증 결과에서 HTML 문서 생성 |
| `truthound.ai` | 선택형 AI 제안, 실행 분석, 검토·승인·적용 |
| `truthound.lineage` | 데이터 계보 및 의존성 분석 |
| `truthound.realtime` | 스트리밍·증분 검증 |
| `truthound.ml` | 머신러닝 기반 이상 탐지와 드리프트 분석 |

### Core 타입

| 타입 | 설명 |
|------|-------------|
| `ValidationRunResult` | 변경할 수 없는 검증 실행 결과 |
| `CheckResult` | 실행에 포함된 개별 검사 결과 |
| `ValidationIssue` | 검증기가 발견한 문제 한 건 |
| `Schema` | 학습하거나 직접 정의한 검증 계약의 스키마 |

## 지원하는 입력 타입

최상위 검증 함수는 다음과 같이 다양한 입력을 받습니다.

```python
import pandas as pd
import polars as pl
import truthound as th

# File paths
run = th.check("data.csv")
run = th.check("data.parquet")
run = th.check("data.json")

# Polars DataFrame / LazyFrame
df = pl.read_csv("data.csv")
run = th.check(df)
run = th.check(df.lazy())

# Pandas DataFrame
pdf = pd.read_csv("data.csv")
run = th.check(pdf)

# Dictionary input
run = th.check({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})

# SQL-backed DataSource
from truthound.datasources.sql import PostgreSQLDataSource

source = PostgreSQLDataSource(
    table="users",
    host="localhost",
    database="mydb",
    user="postgres",
)
run = th.check(source=source)
```

## 오류 처리

```python
import truthound as th
from truthound.datasources.base import DataSourceError
from truthound.validators.base import (
    ValidationTimeoutError,
    ColumnNotFoundError,
    RegexValidationError,
)

try:
    run = th.check("data.csv", catch_exceptions=False)
    if run.issues:
        print(f"Found {len(run.issues)} issues")
except DataSourceError as exc:
    print(f"Data source error: {exc}")
except ValidationTimeoutError as exc:
    print(f"Validation timed out: {exc}")
except ColumnNotFoundError as exc:
    print(f"Column not found: {exc}")
except RegexValidationError as exc:
    print(f"Invalid regex: {exc}")
```

## 타입 힌트

Truthound는 타입 힌트를 제공합니다. 정적 분석을 사용하려면 표준 결과 타입과 해당 기능의 타입을 직접 가져옵니다.

```python
from truthound import ValidationRunResult, check, learn, mask, profile, read, scan
from truthound.core.results import CheckResult
from truthound.datasources.base import BaseDataSource
from truthound.drift import ColumnDrift, DriftReport, compare
from truthound.schema import Schema, ColumnSchema
from truthound.types import Severity
from truthound.validators.base import ValidationIssue, Validator
```

## 관련 문서

- [레퍼런스 개요](../reference/index.md)에서 Python API와 CLI를 찾아볼 수 있습니다.
- [CLI 레퍼런스](../cli/index.md)는 명령줄 사용법을 설명합니다.
- [가이드](../guides/index.md)는 작업별 사용법을 안내합니다.
- [튜토리얼](../tutorials/index.md)은 단계별 실습을 제공합니다.
- [3.0 마이그레이션](../guides/migration-3.0.md)에서 제거된 최상위 이름과 기존 결과 API의 변경 사항을 확인하세요.
