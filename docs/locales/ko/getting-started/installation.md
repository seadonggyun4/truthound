# 설치

기본 패키지만 설치해도 명령줄과 Python에서 별도 설정 없이 데이터를 검증할 수 있습니다. 보고서 생성, 통계 분석, 스트리밍, 개발 도구가 필요할 때 해당 선택 패키지를 추가하세요.

## 준비 사항

- Python 3.11 이상
- 패키지 관리자 `pip` 또는 `uv`
- Polars로 데이터를 처리할 수 있는 로컬 실행 환경

## 기본 패키지와 용도별 설치

```bash
pip install truthound
```

기본 패키지에 포함된 기능은 다음과 같습니다.

- 기본 CLI
- `th.check()`, `th.profile()`, `th.mask()`, `th.scan()`과 Core 결과 자료형
- 로컬 작업 공간 `.truthound/`를 사용하는 기본 검증

필요한 기능에 따라 선택 패키지를 설치합니다.

| 용도 | 설치 명령 |
|----------|---------|
| HTML 보고서 생성 | `pip install "truthound[reports]"` |
| 드리프트 탐지 | `pip install "truthound[drift]"` |
| 머신러닝 기반 이상치 탐지 | `pip install "truthound[anomaly]"` |
| 저장소 백엔드 | `pip install "truthound[stores]"` |
| 스트리밍 검증 | `pip install "truthound[streaming]"` |
| 기여자를 위한 문서 빌드와 검사 | `pip install "truthound[dev,docs]"` |
| 다양한 기능을 함께 사용하는 로컬 환경 | `pip install "truthound[all]"` |

## 선택 패키지 설치 예시

```bash
pip install truthound[reports]
pip install truthound[drift]
pip install truthound[anomaly]
pip install truthound[stores]
pip install truthound[streaming]
pip install truthound[docs]
pip install truthound[dev]
```

## 설치 확인

```bash
truthound --version
python -c "import truthound as th; print(th.__version__)"
```

두 명령 모두 버전을 출력하면 [빠른 시작](quickstart.md)으로 넘어가세요.

## 개발 환경 설정

```bash
uv sync --extra dev --extra docs
uv run python -m pytest -q
uv run python docs/scripts/check_links.py --mkdocs mkdocs.yml README.md CLAUDE.md
uv run mkdocs build --strict
```

## 문제 해결

### 모듈을 불러올 수 없거나 선택 의존성 오류가 발생할 때

`jinja2`, `scipy`, `pyarrow` 등의 패키지가 없다는 오류가 표시되면 해당 기능에 필요한 선택 패키지를 설치하세요.

### CLI는 실행되지만 특정 기능이 없을 때

CLI는 기본 패키지에 포함되지만 다음 기능은 추가 의존성을 사용합니다.

- 보고서 생성에는 `truthound[reports]`가 필요합니다.
- 스트리밍 검증에는 `truthound[streaming]`이 필요합니다.
- 일부 통계·머신러닝 작업에는 `truthound[drift]` 또는 `truthound[anomaly]`가 필요합니다.

### 어떤 패키지를 설치할지 모를 때

먼저 `truthound`를 설치하고 필요한 검사를 실행하세요. 오류 메시지나 가이드에서 요구하는 기능만 추가하면 됩니다.

## 다음 단계

[빠른 시작](quickstart.md)을 따라 해 본 뒤 [첫 데이터 검증](first-validation.md)을 실행하세요.
