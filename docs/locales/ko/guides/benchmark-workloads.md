# 작업량 카탈로그

## 진리 의 근원

Truthound 3.0 패리티 워크로드는 `benchmarks/workloads/`에 따라 리포지션됩니다. 각 매니페스트 핀:

- 테스트용 데이터셋
- 예상된 판결
- 예상된 문제 수
- Truthound 매핑
- GX 매핑
- 스위트 구성

## Tier-1 로컬 정확한 작업량

| 작업량 | 목적 | 예상 된 문제 들 |
| --- | --- | ---: |
| `local-null` | `email`에 비 영 동등 | 1 |
| `local-unique` | `customer_id`의 고유성 패리티 | 1 |
| `local-range` | `age`의 수치 경계 패리티 | 1 |
| `local-schema` | `status`의 스키마 존재 패리티 | 1 |
| `local-mixed-core-suite` | 전달 스키마 계약을 통해 null, 고유 및 범위 검사 결합 | 3 |

## Tier-1 SQL 정확한 작업 부하

SQLite는 현재 릴리스 등급 비교를 위한 표준 SQL 백엔드입니다.

| 작업량 | 목적 | 예상 된 문제 들 |
| --- | --- | ---: |
| `sqlite-null` | 푸시다운 비 null 패리티 `email` | 1 |
| `sqlite-unique` | `customer_id`의 푸시 다운 고유성 패리티 | 1 |
| `sqlite-range` | `age`에 pushdown 숫자 경계 패리티 | 1 |

## SQL 섀도 작업 부하

DuckDB 그림자 워크로드는 자문 트렌드 가시성을 위해서만 추적됩니다.

- `duckdb-null`
- `duckdb-unique`
- `duckdb-range`

이는 현재 비교 세트에서만 Truthound이며 릴리스 등급 확인을 차단하지 않습니다.

## 스위트 구성

| 검증 스위트 | 포함된 작업량 |
| --- | --- |
| `pr-fast` | 로컬 null, 로컬 고유, 로컬 혼합 코어 스위트 |
| `nightly-core` | 모든 로컬 정확한 작업 부하 |
| `nightly-sql` | 모든 SQLite 정확한 작업 부하 플러스 DuckDB 그림자 작업 부하 |
| `release-ga` | 모든 로컬 정확한 워크로드와 모든 SQLite 정확한 워크로드 |

## 테스트 픽스처를 저장소에서 관리하는 이유

Truthound은 벤치마크를 만들기 때문에 리포 트랙 비품에 대한 릴리스 등급 비교를 유지합니다.

- Pull Requests에서 검토 가능
- CI에서 재현 가능
- 코드 변경과 함께 버전 사용 가능
- 작업 부하 의미가 변경될 때의 diffable

## 함께 읽을 문서

- [벤치마크 방법론](benchmark-methodology.md)
- [Great Expectations 비교](gx-parity.md)
