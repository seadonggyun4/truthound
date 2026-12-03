---
title: "데이터 소스 선택 예제"
---

# 데이터 소스 선택 예제

`resolve_data_source(...)`은 가장 중요한 공유 런타임 진입점 중 하나인데, 이는 모든 어댑터가 이를 사용하여 입력이 파일, SQL 문, 데이터 프레임, 스트림, 호출 가능 또는 URI와 유사한 참조인지를 결정하기 때문입니다.

## 대상 독자

- 여러 호스트에 걸쳐 데이터 입력을 표준화하는 플랫폼 팀
- Python 어댑터와 dbt 간에 동일한 품질의 인텐트를 이동하는 사용자
- 데이터 소스 구조의 불일치를 진단하는 운영자

## 사용 시점

이 페이지를 사용하면 “어댑터를 건네준 것”에서 “공유 런타임이 이 소스라고 생각하는 것”으로 실제 매핑해야 합니다.

## 사전 요구 사항

- [데이터 소스 결정](source-resolution.md)의 인기
- 파일, SQL 관계로부터 시작하는 워크플로우에 대한 지식
  데이터 프레임 또는 스트림Dataframe or Stream

## 최소 구성으로 시작하기

```python
from common.runtime import resolve_data_source

local_source = resolve_data_source(data_path="data/users.parquet")
sql_source = resolve_data_source(sql="SELECT * FROM users")
```

첫 번째는 local-path 스타일 소스로 해결됩니다. 두 번째는 호스트 네이티브 연결 경로가 필요한 SQL 소스로 해결됩니다.

## 실전 예제

### 로컬 경로

가장 빠른 온보딩 경로에 로컬 또는 마운트된 경로를 사용합니다.

```python
source = resolve_data_source(data_path="/opt/data/users.parquet")
```

가장 좋은 것:

- Airflow 운영자는 마운트 된 파일을 읽고
- Prefect 및 Mage 개발
- 스테이지 파일 Kestra 스크립트 작업

### SQL 구문

호스트가 이미 기본 연결 스토리를 가지고 있을 때 SQL을 사용한다.

```python
source = resolve_data_source(sql="SELECT * FROM users WHERE ds = CURRENT_DATE")
```

가장 좋은 것:

- Airflow + `connection_id`
- 호스트 어댑터의 웨어하우스 백업 품질 작업

다음을 위한 이상적인 대상:

- 연결 표면이 없는 로컬 제로 구성 실행

### 데이터 프레임

호스트가 이미 데이터를 메모리에 로드한 경우 공유 런타임은 프레임을 직접 수락합니다.

```python
result = data_quality.check(dataframe, rules=[{"column": "id", "type": "not_null"}])
```

가장 좋은 것:

- Dagster 자산 및 운영
- Prefect 작업 및 흐름
- Mage 변환 블록

### 스트림

스트리밍 및 경계 메모리 검사는 오케스트레이션 스트리밍 표면을 사용합니다.

```python
from common.orchestration import StreamRequest, run_stream_check

request = StreamRequest(stream=my_iterable)
```

가장 좋은 것:

- Airflow 스트리밍 사업자
- Kestra 스트림 스크립트
- 공유 런타임 스트리밍 봉투

### dbt의 웨어하우스 관계

dbt 어댑터는 로컬 파일이나 메모리 내 프레임을 해결하지 않습니다. 런타임 경계는 항상 컴파일된 관계입니다.

- `ref("model_name")`
- `source("pkg", "table")`
- 어댑터-파트 SQL 관계 이름

## 운영 환경 적용 방식

- 런북과 예제에서 소스 모양을 명시적으로 유지하십시오.
- 런타임 환경이 이러한 경로를 보장하는 경우에만 로컬 경로를 사용합니다.
- 자격 증명, 재시도 정책 및 시간 초과 시맨틱이 있는 경우에만 SQL 사용
  이미 native host를 사용하고 있습니다.
- 업스트림 코드가 이미 있는 경우 Dagster, Prefect 및 Mage의 데이터 프레임 선호
  데이터 세트를 구성합니다.
- 의도적으로 스트리밍 API를 사용; 청크로 가짜 스트리밍하지 마십시오
  체크포인트 의미론이 없는 무제한 반복자.

## 실패 모드 및 문제 해결

| 증상 | 예상 원인 | 다음 읽기 |
|---------|--------------|-----------|
| SQL preflight는 연결이 필요하다고 말합니다. | zero-config는 SQL 실행을 다루지 않습니다. | [사전 점검과 호환성](preflight-compatibility.md) |
| 로컬 경로는 랩톱에서 작동하지만 호스트에서 실패합니다. | 런타임 파일 시스템은 그 경로를 노출시키지 않습니다. | 호스트 배포 문서 및 비밀/볼륨 구성 |
| 데이터 프레임 메타데이터가 없습니다 | 호스트 우회 결과 직렬화 도우미 | [결과 직렬화](result-serialization.md) |
| 스트리밍 작업은 다시 시작한 후 행을 재처리합니다. | 체크포인트 저장이나 상태 복원이 연결되어 있지 않은 경우 | [스트리밍 검증](../engines/streaming.md) |

## 관련 페이지

- [데이터 소스 결정](source-resolution.md)
- [실패 유형](failure-catalog.md)
- [스트리밍 검증](../engines/streaming.md)
