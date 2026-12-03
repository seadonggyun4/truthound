---
title: Mage io_config.yaml
---

# Mage `io_config.yaml`

Truthound은 Mage의 `io_config.yaml` 또는 `io_config.yml`을 읽을 수 있으므로 데이터 원본 세부 정보가 모든 품질 블록에서 복제되는 대신 Mage 프로젝트와 함께 라이브됩니다.

## 발견 행동

로더는 현재 디렉토리와 부모 디렉토리를 검색합니다:

- `io_config.yaml`
- `io_config.yml`

조회는 읽기 전용입니다. 설정 파일이 발견되지 않으면 Truthound은 여전히 안전한 런타임 기본값으로 돌아갑니다.

## 예제 모양

```yaml
default:
  TRUTHOUND_ENGINE: truthound
  TRUTHOUND_TIMEOUT: 300

data_sources:
  warehouse:
    type: postgres
    host: localhost
    port: 5432
    database: analytics
    username: ${PGUSER}
    password: ${PGPASSWORD}

  bronze_users:
    type: file
    path: data/bronze/users.parquet
    format: parquet
```

## 지원되는 소스 패밀리

설정 레이어는 다음과 같은 공통 소스 패밀리를 지원합니다.

- 파일 백업 입력
- PostgreSQL 또는 MySQL
- Snowflake, BigQuery, 레드시프트
- S3, GCS 및 Azure 스타일의 개체 저장소
- 추가 옵션을 포함한 사용자 정의 소스 정의

## 환경 변수 해상도

환경 설정 값을 읽을 때 `${PGPASSWORD}`과 같은 위치 지정자가 해결됩니다. 이는 체크인된 프로젝트 파일의 비밀을 유지합니다.

## 그것을 사용하는 방법

```python
from truthound_mage import load_io_config

io_config = load_io_config()
source = io_config.get_source("warehouse")
```

실제로 많은 팀들이 모든 블록에서 `load_io_config()`을 직접 호출하지 않습니다. 그들은 헬퍼 파일에서 한 번 중앙 집중화하고 결과 소스 구성을 블록 팩토리에 전달합니다.

## 운영 지침

- 모든 환경에서 소스 이름을 안정적으로 유지
- 환경이 지원하는 자격 증명을 문자적인 비밀보다 선호
- `io_config.yaml`을 임시 로컬 상태가 아닌 프로젝트 인프라로 취급

## 관련 페이지

- [프로젝트 레이아웃](project-layout.md)
- [활용 예제](recipes.md)
