---
title: "플랫폼 선택"
---

# 플랫폼 선택

Truthound는 여섯 오케스트레이션 플랫폼을 지원합니다. 이미 운영 중인 환경, 팀이 규칙을 작성하는 언어, 검증 결과를 확인할 위치를 기준으로 선택하세요.

## 팀이 익숙한 환경에서 시작하기

- DAG와 예약 작업을 운영하는 팀에는 Airflow가 적합합니다.
- 소프트웨어 정의 자산을 중심으로 일한다면 Dagster를 선택하세요.
- Python으로 플로우를 작성하고 필요할 때 설정을 저장하려면 Prefect를 사용하세요.
- 웨어하우스의 모델 YAML에 품질 규칙을 작성한다면 dbt가 적합합니다.
- 기존 Mage 프로젝트의 블록에 검사를 추가하려면 Mage를 사용하세요.
- Python 스크립트 태스크나 YAML 플로우 템플릿 생성이 필요하면 Kestra를 선택하세요.

## 선택 기준

| 필요한 작업 | 플랫폼 | 선택 이유 |
| --- | --- | --- |
| 기존 DAG에서 품질 검사를 예약 실행 | [Airflow](airflow/index.md) | Airflow의 Operator, Sensor, Hook, SLA 콜백을 그대로 사용합니다. |
| 자산·메타데이터와 검사 결과를 연결 | [Dagster](dagster/index.md) | 자산, op, 자산 검사에서 `DataQualityResource`를 공유할 수 있습니다. |
| Python 플로우를 여러 환경에 배포하고 설정 재사용 | [Prefect](prefect/index.md) | 설정은 블록에 저장하고 실행 절차는 태스크와 플로우로 작성합니다. |
| SQL 프로젝트 설정에서 검증 규칙 작성 | [dbt](dbt/index.md) | 기존 dbt 워크플로우에 generic test와 매크로를 추가합니다. |
| Mage 프로젝트에 블록 단위 검사 추가 | [Mage](mage/index.md) | 변환 블록과 센서를 사용하며 `io_config.yaml`에서 설정을 읽습니다. |
| 플로우 YAML 생성 또는 Python 스크립트 태스크 실행 | [Kestra](kestra/index.md) | 스크립트 도우미와 플로우 생성기가 Kestra 실행 모델에 맞습니다. |

## 연동 방식 비교

| 플랫폼 | 연동 단위 | 주요 용도 | 운영 구성 |
| --- | --- | --- | --- |
| Airflow | Operator, Sensor, Hook | DAG, SLA, 검사 결과에 따른 태스크 진행 제어 | 스케줄러, 작업자, 연결 |
| Dagster | 리소스, op, 자산, 자산 검사 | 자산별 품질 관리 | 정의, 리소스, 메타데이터 |
| Prefect | 블록, 태스크, 플로우 | Python으로 작성한 설정을 저장해 재사용 | 배포, 작업 풀, 블록 |
| dbt | generic test, 매크로, run-operation | SQL 검증 및 웨어하우스 규칙 적용 | 패키지, 어댑터, CI |
| Mage | 변환·센서·조건 블록 | 프로젝트 안에서 가벼운 품질 검사 | 로컬 설정, Mage 런타임 |
| Kestra | Python 스크립트, 플로우 생성기, 출력 | YAML 워크플로우 생성과 스크립트 태스크 실행 | 네임스페이스, 플로우, 태스크 출력 |

## 별도 설정을 최소화하려면

- Python으로 시작한다면 Dagster와 Prefect에서 바로 검증을 실행하기 쉽습니다.
- SQL 모델의 YAML에 품질 규칙을 함께 관리한다면 dbt를 사용하세요.
- 기존 Mage 또는 Kestra 프로젝트에는 블록이나 태스크로 검사를 추가할 수 있습니다.
- Airflow도 로컬 파일로 시작하기 쉽습니다. SQL 소스에 접근하려면 연결을 설정해야 합니다.

## 설정을 명시적으로 관리하려면

- **Airflow**: DAG 의존성, 태스크 재시도, 스케줄러의 운영 정책을 재사용합니다.
- **Dagster**: 메타데이터가 풍부한 자산과 검사 결과를 카탈로그에서 함께 조회합니다.
- **Prefect**: 저장한 블록과 배포별 설정을 재사용합니다.
- **dbt**: 환경별 프로필과 어댑터를 선택하고 웨어하우스 정책을 적용합니다.
- **Kestra**: 플로우를 YAML로 생성하고 Kestra의 네이티브 출력을 사용합니다.
- **Mage**: 외부 의존성을 최소화하고 프로젝트 안에서 설정을 탐색합니다.

## 검증 엔진 선택

공식 호스트 연동의 기본 엔진은 Truthound입니다.

- 기본 문서와 예제는 Truthound 엔진을 기준으로 작성되었습니다.
- Great Expectations나 Pandera를 운영 중이라면 호스트별 사용 방식을 정하기 전에 공유 런타임과 [엔진 가이드](engines/index.md)를 확인하세요.
- 스트리밍, 드리프트, 이상치 탐지, 수명주기 훅을 사용하려면 선택한 호스트와 엔진 조합에서 해당 작업을 지원하는지 배포 전에 확인하세요.

## 선택하기 전에 확인할 사항

1. 실행에 필요한 자격 증명과 비밀 값은 어디에서 관리합니까?
2. 호스트 설정을 저장해 재사용해야 합니까, 아니면 매 실행 시 임시 설정으로 충분합니까?
3. 품질 규칙을 Python, DAG 설정, SQL/YAML 중 어디에 작성하면 가장 명확합니까?
4. 호스트의 메타데이터나 UI에서 품질 결과를 확인해야 합니까?
5. 처음에는 CI 또는 배치 작업에서만 사용할 계획입니까, 아니면 운영 워크플로우에 바로 연결합니까?

## 플랫폼별 권장 읽기

- [Airflow](airflow/index.md)
- [Dagster](dagster/index.md)
- [Prefect](prefect/index.md)
- [dbt](dbt/index.md)
- [Mage](mage/index.md)
- [Kestra](kestra/index.md)
- [공유 런타임](common/index.md)
