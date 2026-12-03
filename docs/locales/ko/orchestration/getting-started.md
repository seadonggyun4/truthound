---
title: "시작하기"
---

# 시작하기

이 페이지에서는 가능한 한 빨리 설치에서 유효성이 검사된 실행으로 전환한 다음, 더 많은 제어가 필요할 때 다음에 어디로 가야 하는지 보여줍니다.

## 사전 요구 사항

- [지원되는 호환성 튜플](compatibility.md)과 일치하는 Python
- `truthound>=3.0,<4.0`
- 하나의 호스트 패키지 또는 런타임 표면:
  - Airflow
  - Dagster
  - Prefect
  - dbt
  - Mage
  - Kestra

## 플랫폼 패키지로 Truthound 3.x 설치

```bash
pip install truthound-orchestration "truthound>=3.0,<4.0"
pip install truthound-orchestration[airflow] "truthound>=3.0,<4.0"
pip install truthound-orchestration[dagster] "truthound>=3.0,<4.0"
pip install truthound-orchestration[prefect] "truthound>=3.0,<4.0"
pip install truthound-orchestration[mage] "truthound>=3.0,<4.0"
pip install truthound-orchestration[kestra] "truthound>=3.0,<4.0"
```

`truthound-orchestration 3.x`은 `Truthound 3.x`만 지원합니다.

공유 런타임 도우미 또는 엔진 계약만 필요한 경우 기본 패키지를 사용합니다. 해당 호스트에 대한 호스트 네이티브 통합 경계 및 호환성 보장을 원할 때 추가 플랫폼을 설치합니다.

## 빠른 첫 실행

스케줄러를 선택하기 전에 Truthound-first 경로를 올바르게 확인하려면 공유 런타임을 직접 사용하십시오.

```python
import polars as pl

from common.engines import TruthoundEngine

engine = TruthoundEngine()
data = pl.read_csv("data.csv")

result = engine.check(data)
print(result.status.name)
```

왜 이것이 추가 설정없이 작동하는지 :

- 엔진 선택 시 Truthound으로 자동 분해
- Truthound `check()` 경로에 생략된 규칙은 자동 schema 검증을 가능하게 합니다
- 생략된 런타임 컨텍스트는 기본적으로 실행 ephemeral 및 non-persistent를 유지합니다.
- 결과 페이로드는 플랫폼 어댑터가 나중에 래핑하는 것과 동일한 의미 체계를 사용합니다.

## 플랫폼별 제로 구성 빠른 시작

### Airflow

```python
from truthound_airflow.operators import DataQualityCheckOperator

check = DataQualityCheckOperator(
    task_id="check_users",
    data_path="/opt/airflow/data/users.parquet",
    rules=[{"column": "user_id", "type": "not_null"}],
)
```

소스가 로컬 경로이거나 이미 Airflow 내에서 관리하는 연결 기반 쿼리일 때 이 경로를 사용합니다.

### Dagster

```python
from dagster import Definitions, asset
from truthound_dagster.resources import DataQualityResource

@asset
def validated_users(data_quality: DataQualityResource):
    return data_quality.check(load_users(), rules=[{"column": "id", "type": "not_null"}])

defs = Definitions(resources={"data_quality": DataQualityResource()})
```

`DataQualityResource()`은 표준 Dagster 제로 구성 진입점입니다.

### Prefect

```python
from prefect import flow
from truthound_prefect.tasks import data_quality_check_task

@flow(name="validate-users")
async def validate_users(data):
    return await data_quality_check_task(
        data=data,
        rules=[{"column": "id", "type": "not_null"}],
    )
```

저장된 블록을 생략하면 Prefect은 해당 실행에 대해 메모리 내 Truthound 백업 구성을 사용합니다.

### dbt

```yaml
# packages.yml
packages:
  - package: truthound/truthound
    version: ">=3.0.0,<4.0.0"
```

```yaml
# models/schema.yml
version: 2

models:
  - name: stg_users
    tests:
      - truthound.truthound_check:
          rules:
            - column: user_id
              check: not_null
```

`dbt deps`를 실행한 뒤 `dbt test`을 실행하세요. 공식 통합 프로젝트에서는 문서에 설명한 대로 패키지 이름을 명시하는 것이 가장 안전합니다.

### Mage

```python
from truthound_mage import CheckTransformer, CheckBlockConfig

transformer = CheckTransformer(
    config=CheckBlockConfig(
        auto_schema=True,
        rules=[{"column": "id", "type": "not_null"}],
    )
)
result = transformer.execute(dataframe)
```

### Kestra

```python
from truthound_kestra.scripts import check_quality_script

result = check_quality_script(
    input_uri="data/users.parquet",
    rules=[{"column": "id", "type": "not_null"}],
)
```

## Zero-Config에서 기대할 수있는 것

첫 번째 단계는 의도적으로 보수적입니다.

- 기본 엔진: Truthound
- 기본 정책: `safe_auto`
- 기본 런타임 컨텍스트: ephemeral
- 기본 지속성: 비활성화됨
- 기본 호스트 검색: 읽기 전용

즉, 선택하지 않는 한 숨겨진 작업 공간 생성, 생성된 문서 또는 저장된 실행 상태 없이 빠른 결과를 얻을 수 있습니다.

## 다음 갈 곳

필요한 것을 기반으로 다음 페이지를 선택하십시오.

- [플랫폼 선택](choose-a-platform.md) 호스트를 계속 비교하는 경우
- [아키텍처](architecture.md) 런타임 경계를 이해하고 싶다면
- [제로 설정](zero-config.md) 발견 규칙 및 지속성 보장
- 테스트된 호스트 및 Python 튜플에 대한 [호환성](compatibility.md)
- 설치, 실행 전 검사 또는 직렬화 시간에서 첫 번째 실행이 실패하는 경우 [문제 해결](troubleshooting.md)

## 더 많은 제어가 필요할 때

다음 경우에는 기본 설정에서 명시적 설정으로 전환하세요.

- 소스는 자격 증명 또는 호스트별 연결 객체가 필요합니다.
- Prefect 블록을 지속하거나 Dagster 리소스 구성을 재사용할 수 있습니다.
- 엔진 수명주기 튜닝, 일괄 처리, 스트리밍 또는 고급 관찰 기능이 필요함
- Truthound-첫 번째 경로 대신 Great Expectations 또는 판데라를 채택하고 있습니다.
- dbt 또는 워크플로 릴리스 게이트에 대해 반복 가능한 CI 동작이 필요함

이 경로는 모두 플랫폼과 이 사이트의 공유 런타임 섹션에 포함되어 있습니다.
