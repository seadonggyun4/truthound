# 문서 배포 검증

공개 문서의 빌드, 배포, 복구 시 사용하는 운영 가이드입니다.

## Vercel 자동 배포

`truthound-docs` 프로젝트는 Hobby 플랜과 GitHub의
`seadonggyun4/Truthound` 저장소를 사용합니다. `main` push는 운영 문서를,
다른 브랜치와 pull request는 인증이 필요한 Preview를 배포합니다.
`vercel.json`에서 설치·빌드 명령, 출력 디렉터리 `site`, `/ko/` 호환
영구 리디렉션을 관리합니다. 설치 도구는 임시 가상환경에 격리합니다. Vercel이 제공하는 Python에서
`uv sync --frozen --extra docs`로 의존성을 설치하며, Docs CI는 같은 lockfile을 Python 3.11에서 검증합니다. `sh docs/scripts/build_site.sh`로 공개 문서를 검증하고 빌드합니다.
오케스트레이션 문서는 커밋된 스냅샷을 사용하며 빌드 도중 외부 main을 가져오지 않습니다.
API나 서버리스 실행 환경은 배포하지 않습니다.

대표 주소는 `https://www.truthound-docs.tech/`입니다. 한국어는 `/`, 영어는
`/en/` 경로를 사용합니다. 운영 문서는 검색 엔진 수집을 허용합니다.
Preview에는 Vercel 인증과 Preview 검색 제외 정책이 적용되며 소스맵 보호도 유지합니다.
기존 호스팅 설정은 제거합니다. 이미 게시된 패키지 메타데이터는 수정할 수 없으므로
다음 패키지·플러그인 배포부터 새 주소가 제공됩니다.

루트 도메인 `truthound-docs.tech`는 `www.truthound-docs.tech`로 이동합니다. 이전 `truthound-docs.vercel.app` 주소는 요청한 경로와 쿼리를 유지하여 대표 도메인으로 영구 리디렉션됩니다. 이미 게시된 패키지·Registry의 이전 링크도 이 리디렉션으로 계속 사용할 수 있으며, 소스 메타데이터는 대표 주소를 사용합니다. 도메인 리디렉션은 Vercel Project Domains에서 관리하며, `vercel.json`은 `/ko/` 경로 호환 규칙을 유지합니다.

## 저장소 설정 확인

- [ ] Vercel 소스 저장소는 `seadonggyun4/Truthound`
- [ ] 운영 분지는 `main`입니다
- [ ] 빌드 명령 `sh docs/scripts/build_site.sh`
- [ ] 게시 디렉토리는 `site`입니다.
- [ ] 배포된 사이트는 `https://www.truthound-docs.tech/`을 표준 문서 URL로 사용합니다.
- [ ] docs 연산자 runbook은 public docs 호스트를 유일한 MkDocs 배포 표면으로 처리합니다.

## Repo 설정 체크리스트

- [ ] `mkdocs.yml` 세트 `site_url: https://www.truthound-docs.tech/`
- [ ] `mkdocs.yml`은 단계적 전체 문서 트리에서 빌드
- [ ] `mkdocs.public.yml`은 단계적 공개 문서 트리에서 빌드
- [ ] repo 소유 문서 빌드 스크립트에서 `vercel.json` 점
- [ ] `docs/public_docs.yml` 섹션 접두어 및 제외를 포함하여 공개 문서 매니페스트를 정의합니다.
- [ ] `docs/orchestration/`은 `truthound-orchestration`에서 미러링된 확인된 스냅샷입니다.
- [ ] `docs/ai/`은 공공의 `truthound.ai` 계약을 설명하는 로컬 유지 관리 기술 섹션입니다.
- [ ] docs 검증은 대시 보드를 확인하고 Depot 페이지는 Vercel 사이트 내에서 호스팅되지 않습니다.
- [ ] `scripts/fetch-external-docs.sh orchestration`은 오케스트레이션 스냅샷을 위한 표준 사전 출시 동기화 단계입니다.
- [ ] 전체 및 공용 문서는 각각의 MkDocs 빌드 전에 실행
- [ ] 브랜드 자산은 변하지 않습니다.
  - [ ] `assets/truthound_banner.png`
  - [ ] `assets/truthound_icon.png`은 MkDocs 로고 또는 파비콘 소스가 아닌 작은 정적 브랜드 자산으로 남아 있습니다.
  - [ ] MkDocs 설정에서 기존 팔레트 구성
  - [ ] MkDocs 설정이 `theme.logo` 또는 `theme.favicon`를 설정하지 않음

## 생성된 사이트 체크리스트

로컬 또는 Vercel 빌드 후 `site/`에 따라 다음을 모두 확인합니다.

- [ ] `site/index.html`에는 3.0 랜딩 카피와 확장된 포털 탐색이 포함되어 있습니다.
- [ ] `site/tutorials/index.html` 존재
- [ ] `site/cli/index.html` 존재
- [ ] `site/python-api/index.html` 존재
- [ ] `site/reference/index.html` 존재
- [ ] `site/ai/index.html`은 AI 개요를 존재하고 렌더링합니다.
- [ ] `site/ai/system-boundary/index.html`은 AI 경계 문서를 존재 하 고 렌더링합니다.
- [ ] `site/orchestration/index.html` 존재 하 고 오케스트레이션 개요를 렌더링
- [ ] `site/orchestration/airflow/index.html`은 통합 섹션 아래에 하나의 플랫폼 페이지를 존재하고 렌더링합니다.
- [ ] `site/orchestration/airflow/observability-alerting/index.html`은 확장 된 플랫폼 하위 가이드를 존재 하 고 렌더링합니다.
- [ ] `site/orchestration/common/index.html`이 존재하며 공유 런타임 개요를 렌더링합니다.
- [ ] `site/orchestration/common/engine-resolution-selection/index.html`은 공유 런타임 딥 다이브를 존재하며 렌더링합니다.
- [ ] `site/orchestration/engines/index.html`은 엔진 개요를 생성하고 렌더링합니다.
- [ ] `site/orchestration/engines/capability-matrix/index.html`은 고급 엔진 가이드를 존재 하 고 렌더링합니다.
- [ ] `site/orchestration/enterprise/index.html`은 엔터프라이즈 운영 개요를 존재하고 렌더링합니다.
- [ ] `site/orchestration/enterprise/rollout-topologies/index.html`은 엔터프라이즈 운영 서브 가이드를 존재 하 고 렌더링합니다.
- [ ] `site/releases/latest-benchmark-summary/index.html` 존재하며 검증 된 벤치 마크 번호를 보여줍니다
- [ ] `site/releases/truthound-3.1/index.html`은 AI 표면과 문서의 릴리스 노트 구조 조정을 보여줍니다.
- [ ] `site/sitemap.xml` 존재
- [ ] `site/search/search_index.json` 존재
- [ ] 홈 페이지 배너에서 해결 `assets/truthound_banner.png`
- [ ] 벤치 마크 요약 아이콘 배너는 `assets/Truthound_icon_banner.png`에서 해결
- [ ] 단계적 공개 문서 트리는 `docs/public_docs.yml`에서 공개 매니페스트 확장을 반영합니다.
- [ ] 가져온 오케스트레이션 페이지는 생성된 소스 배너와 업스트림 편집 링크를 렌더링합니다.

## 검색 및 사이트 맵 체크리스트

- [ ] `sitemap.xml`에는 `docs/public_docs.yml`에서 `expected_page_count`에 의해 선언 된 페이지의 수가 정확히 포함됩니다.
- [ ] `sitemap.xml` 포함 사항:
  - [ ] home
  - [ ] tutorials
  - [ ] CLI 참조
  - [ ] AI 개요
  - [ ] AI 시스템 경계
  - [ ] 파이썬 API 참조
  - [ ] performance
  - [ ] 벤치마크 방법론
  - [ ] Great Expectations 비교
  - [ ] 최신 검증 된 벤치 마크 요약
  - [ ] 오케스트레이션 개요
  - [ ] 관현악 기류
  - [ ] 오케스트레이션 공유 런타임
  - [ ] 오케스트레이션 공유 런타임 딥 다이브
  - [ ] 오케스트레이션 엔진
  - [ ] 오케스트레이션 엔진 기능 매트릭스
  - [ ] 오케스트레이션 엔터프라이즈 기능
  - [ ] 오케스트레이션 엔터프라이즈 롤아웃 토폴로지
- [ ] `search_index.json`에는 `docs/public_docs.yml`에서 `expected_page_count`에 의해 선언 된 페이지의 수가 정확히 포함됩니다.
- [ ] `search_index.json` 포함:
  - [ ] `TruthoundContext`
  - [ ] `ValidationRunResult`
  - [ ] `truthound.ai`
  - [ ] `Great Expectations`
  - [ ] `benchmark`
  - [ ] `release-grade`
  - [ ] `Truthound Orchestration`
- [ ] `search_index.json`는 수입한 오케스트레이션 가족을 포함합니다:
  - [ ] `shared runtime`
  - [ ] `engine`
  - [ ] `enterprise`
  - [ ] `airflow`
  - [ ] `prefect`
  - [ ] `dbt`
- [ ] `sitemap.xml`이나 `search_index.json`은 중복된 레거시 마크다운 파일을 명시적으로 제외하지 않습니다.

## 콘텐츠 검증 체크리스트

- [ ] 홈 페이지는 전환 스냅샷이 아닌 완성된 3.0 릴리스처럼 읽습니다.
- [ ] 주 문서는 `RC1`을 현재 릴리스 노트로 취급하지 않습니다.
- [ ] 벤치마크 페이지는 반복된 `GA` 문구 대신 `release-grade`, `fixed-runner benchmark verification` 또는 `verified benchmark summary`를 사용합니다.
- [ ] README와 문서 사이트는 현재 벤치 마크 위치 Great Expectations에 대해 동의합니다.
- [ ] Home, Core, AI, Orchestration, Release Notes, ADR 및 Legacy / 아카이브는 모두 공개 탐색에서 검색 할 수 있습니다.
- [ ] 코어 네이비에서 시작하기, 튜토리얼, 가이드, 레퍼런스, 개념과 아키텍처에 대해 공개
- [ ] 대시보드와 디포 문서는 공개 MkDocs 표면 밖에 남아 있습니다.
- [ ] AI 문서는 핵심 역 수입을 암시하지 않고 첨가제 `truthound.ai` 네임스페이스를 설명합니다.
- [ ] 가져온 오케스트레이션 페이지는 `truthound-orchestration`을 업스트림 소스 저장소로 식별합니다.
- [ ] 소스 배너 편집 링크 대상 `https://github.com/seadonggyun4/truthound-orchestration/edit/main/docs/...`

## 로컬 확인 명령

full 참조 문서는 선택형 Core UI 문서를 유지합니다. 한국어 검사에 `--surface full`을
사용하면 알려진 Core UI 세 경로의 링크만 허용합니다. 한국어 분량 기준이나 외부 UI 링크
차단은 완화하지 않습니다. public 빌드는 기본 경로 정책과 공개 manifest의 제외 규칙을
유지합니다. 다음 빌드가 `site/`를 덮어쓰기 전에 각 빌드의 검사를 실행하세요.

```bash
sh scripts/fetch-external-docs.sh orchestration
python docs/scripts/prepare_public_docs.py --mode full
python docs/scripts/prepare_public_docs.py --mode public
python docs/scripts/check_links.py --mkdocs mkdocs.yml README.md CLAUDE.md build/full-docs
python docs/scripts/check_links.py --mkdocs mkdocs.public.yml build/public-docs
python -m mkdocs build --strict
python docs/scripts/verify_korean_docs.py --site-dir site --surface full
python -m mkdocs build --strict -f mkdocs.public.yml
python docs/scripts/verify_public_surface.py --manifest docs/public_docs.yml --site-dir site
```

## 함께 읽을 문서

- [성과와 벤치마크](performance.md)
- [벤치마크 방법론](benchmark-methodology.md)
- [최근 검증한 벤치마크 결과](../releases/latest-benchmark-summary.md)
- [Truthound AI 개요](../ai/index.md)
- [Truthound 오케스트레이션 개요](../orchestration/index.md)

## 공개 배포 식별 정보

공개·한국어 빌드 gate 이후 `deployment-manifest.json`에 소스 Git 커밋, 패키지 버전과 명시적으로 허용한 공개 검증 문서의 SHA-256 해시만 기록합니다. 허용 목록에는 MCP 참조·작업 안내·재현 예제, 기존 파일·CLI 진입 문서, CI 검사와 배포 검증 문서가 두 언어로 포함됩니다. 환경 변수, 비공개 기록, 임의 파일을 수집하지 않습니다. 이 기록은 Release CI 성공이나 PyPI 게시 증거를 대신하지 않습니다.

`https://www.truthound-docs.tech/deployment-manifest.json`의 `source_commit`이 최종 목표 커밋과 같은지 확인하고 고정된 공개 페이지 각각의 실제 응답 바이트를 `page_sha256`과 대조합니다. 이전 커밋, 누락 페이지, 해시 불일치는 배포 검증 실패입니다. 기본 한국어 페이지는 `/guides/.../`, 영어는 `/en/guides/.../`를 사용합니다. HTTP 200과 문구 일치만으로 배포 커밋을 증명하지 않습니다.

## 방문 및 성능 통계

운영 문서는 Hobby의 Vercel Web Analytics와 무료 Speed Insights를 사용합니다. Preview와 로컬 빌드는 이벤트를 전송하지 않습니다. 페이지 URL의 쿼리 문자열과 fragment를 제거하며 사용자 정의 이벤트는 설정하지 않습니다. 문서 방문 통계이며 PyPI 다운로드 수와는 별개입니다. Speed Insights Plus는 활성화하지 않습니다.
