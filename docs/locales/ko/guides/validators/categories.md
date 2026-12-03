# 검증기 카테고리

검증기는 런타임 레지스트리에 카테고리별로 등록됩니다. 선택 의존성과 실행 환경에 따라 사용할 수 있는 검증기가 달라집니다. 현재 설치된 검증기와 카테고리를 확인하려면 `truthound.validators.list_validators()`와 `truthound.validators.list_categories()`를 호출하세요. 보안, 최적화, 스트리밍, SDK 등의 지원 모듈 이름이 모두 레지스트리의 카테고리로 반환되는 것은 아닙니다.

---

## 카테고리 개요

### 레지스트리에 등록된 검증기 카테고리

| 분류 | 모듈 경로 | 설명 |
|----------|-------------|-------------|
| [schema](#schema) | `truthound.validators.schema` | 테이블 구조, 열 유형 |
| [completeness](#completeness) | `truthound.validators.completeness` | null, NaN, 빈 값 |
| [uniqueness](#uniqueness) | `truthound.validators.uniqueness` | 중복, 기본 키 |
| [분포](#distribution) | `truthound.validators.distribution` | 범위, 세트, 통계 |
| [string](#string) | `truthound.validators.string` | 패턴, 형식 검증 |
| [datetime](#datetime) | `truthound.validators.datetime` | 날짜/시간 유효성 검사 |
| [aggregate](#aggregate) | `truthound.validators.aggregate` | 통계 집계 |
| [cross_table](#cross_table) | `truthound.validators.cross_table` | 멀티 테이블 체크 |
| [query](#query) | `truthound.validators.query` | 표현식 기반 |
| [multi_column](#multi_column) | `truthound.validators.multi_column` | 열 관계 |
| [table](#table) | `truthound.validators.table` | 표 메타데이터 |
| [geospatial](#geospatial) | `truthound.validators.geospatial` | 지리 좌표 |
| [drift](#drift) | `truthound.validators.drift` | 분포 드리프트 |
| [anomaly](#anomaly) | `truthound.validators.anomaly` | 이상치 감지 |
| [referential](#referential) | `truthound.validators.referential` | 외래 키와 부모 레코드가 없는 참조 |
| [timeseries](#timeseries) | `truthound.validators.timeseries` | 시계열 검증 |
| [business_rule](#business_rule) | `truthound.validators.business_rule` | 체크섬, 국제 은행 계좌 번호(IBAN), 부가가치세(VAT) 번호 |
| [profiling](#profiling) | `truthound.validators.profiling` | 고유값 개수와 엔트로피 |
| [localization](#localization) | `truthound.validators.localization` | 국가·지역별 식별자 |
| [ml_feature](#ml_feature) | `truthound.validators.ml_feature` | 특성 검증 |
| [privacy](#privacy) | `truthound.validators.privacy` | GDPR, CCPA 준수 |

### 지원 모듈 (레지스트리 카테고리 아님)

| 모듈 | 위치 | 설명 |
|--------|----------|-------------|
| [sdk](custom-validators.md) | `truthound.validators.sdk` | 사용자 정의 검증기 개발 |
| [security](security.md) | `truthound.validators.security` | SQL 주입, ReDoS 보호 |
| [i18n](i18n.md) | `truthound.validators.i18n` | 국제화 (15개 언어) |
| [timeout](#timeout) | `truthound.validators.timeout` | 분산된 시간 제한 관리 |
| [streaming](#streaming) | `truthound.validators.streaming` | 실시간 검증 |
| [memory](#memory) | `truthound.validators.memory` | 메모리 효율적인 처리 |
| [optimization](optimization.md) | `truthound.validators.optimization` | DAG 실행, 프로파일링 |

---

## 스키마 <span id="schema"></span>

테이블 구조, 열 정의 및 데이터 형식 유효성 검사.

**하위 모듈:**
- `column_exists` - 열 존재 확인
- `column_count` - 행/열 수 유효성 검사
- `column_type` - 데이터 형식 유효성 검사
- `column_order` - 열 순서
- `table_schema` - 전체 스키마 일치
- `column_pair` - 열 쌍 관계
- `multi_column` - 복합 키 검증
- `referential` - 참조 무결성
- `multi_column_aggregate` - 다중 열 계산
- `column_pair_set` - 열 쌍의 집합 포함 여부

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `ColumnExistsValidator` | 필요한 열이 존재하는지 확인 |
| `ColumnNotExistsValidator` | 금지된 열이 없는지 확인 |
| `ColumnCountValidator` | 열 수 검증 (정확한/범위) |
| `RowCountValidator` | 행 수 검증 (정확한/범위) |
| `ColumnTypeValidator` | 열 데이터 형식 검증 |
| `ColumnOrderValidator` | 열 순서 검사 |
| `TableSchemaValidator` | 전체 스키마 검사 |
| `ColumnPairValidator` | 열 쌍 관계 검증 |
| `MultiColumnUniqueValidator` | 복합 키 고유성 검증 |
| `ReferentialIntegrityValidator` | 외래 키 참조 검사 |
| `MultiColumnSumValidator` | 열의 합이 목표값과 일치하는지 검사합니다 |
| `MultiColumnCalculationValidator` | 산술 관계 검증 |
| `ColumnPairInSetValidator` | 열 값의 쌍이 허용 집합에 포함되는지 검사합니다 |
| `ColumnPairNotInSetValidator` | 열 값의 쌍이 금지 집합에 속하지 않는지 검사합니다 |

---

## 완전성 <span id="completeness"></span>

누락된 값: null, NaN, 빈 문자열, 공백을 감지합니다.

**하위 모듈:**
- `null` - null 값 감지
- `empty` - 빈 문자열 감지
- `conditional` - 조건부 null 유효성 검사
- `default` - 기본값 감지
- `nan` - NaN 및 무한대 감지

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `NullValidator` | null 값 감지 |
| `NotNullValidator` | 결측값이 하나도 없는지 확인합니다. |
| `CompletenessRatioValidator` | 최소 완전성 비율 검증 |
| `EmptyStringValidator` | 빈 문자열을 검색합니다 |
| `WhitespaceOnlyValidator` | 공백만 포함하는 값을 검색합니다 |
| `ConditionalNullValidator` | 조건에 따라 null 검사 |
| `DefaultValueValidator` | 자리표시자와 기본값 탐지 |
| `NaNValidator` | NaN 값을 검색합니다. |
| `NotNaNValidator` | NaN 값이 하나도 없는지 확인합니다. |
| `NaNRatioValidator` | 최대 NaN 비율을 검증합니다 |
| `InfinityValidator` | 무한대 값 감지 |
| `FiniteValidator` | 모든 값이 유한한지 확인 |

---

## 고유성 <span id="uniqueness"></span>

값 구분, 중복 및 키 제약 조건을 검증합니다.

**하위 모듈:**
- `unique` - 기본 고유성 검사
- `duplicate` - 중복 감지
- `primary_key` - 기본 키와 복합 키 검증
- `distinct_values` - 고유값에 대한 제약
- `within_record` - 기록 수준의 고유성
- `approximate` - HyperLogLog 대략적인 수

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `UniqueValidator` | 열 값이 고유하도록 보장 |
| `UniqueRatioValidator` | 고유한 값 비율 검증 |
| `DistinctCountValidator` | 고유값 개수가 허용 범위에 있는지 검증합니다. |
| `DuplicateValidator` | 중복된 값을 감지합니다 |
| `DuplicateWithinGroupValidator` | 그룹 내에서 중복 검색 |
| `PrimaryKeyValidator` | 기본 키의 고유성과 결측값 부재 검증 |
| `CompoundKeyValidator` | 복합 기본 키 검사 |
| `DistinctValuesInSetValidator` | 모든 고유값이 지정한 집합에 포함되어야 합니다. |
| `DistinctValuesEqualSetValidator` | 고유값 집합이 지정된 집합과 정확히 일치해야 합니다. |
| `DistinctValuesContainSetValidator` | 고유값 집합이 지정한 집합의 모든 원소를 포함해야 함 |
| `DistinctCountBetweenValidator` | 고유값 개수가 지정 범위에 있는지 확인 |
| `UniqueWithinRecordValidator` | 각 행 내에서 고유한 값 |
| `AllColumnsUniqueWithinRecordValidator` | 행당 고유한 값 |
| `ColumnPairUniqueValidator` | 컬럼 쌍 고유성 |
| `HyperLogLog` | 고유값 개수 근사 계산 도구 |
| `ApproximateDistinctCountValidator` | HyperLogLog로 고유값 개수 추정 |
| `ApproximateUniqueRatioValidator` | 대략적인 고유 비율 |

---

## 분포 <span id="distribution"></span>

값 범위, 집합 및 통계 분포를 검증합니다.

**하위 모듈:**
- `range` - 숫자 범위 유효성 검사
- `set` - 회원 자격 확인 설정
- `monotonic` - 단조성 검사
- `outlier` - IQR/Z 점수 이상 검출
- `quantile` - 분위수 검증
- `distribution` - 분포 모양 검증
- `statistical` - KL 발산, 치 광장

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `BetweenValidator` | 양 끝값을 포함한 범위 내의 값 |
| `RangeValidator` | 경계값 포함 여부를 설정할 수 있는 범위 |
| `PositiveValidator` | All values > 0 |
| `NonNegativeValidator` | All values >= 0 |
| `InSetValidator` | 값은 허용된 세트에 있어야 합니다. |
| `NotInSetValidator` | 값은 금지된 세트에 있으면 안 됩니다. |
| `IncreasingValidator` | 단조 증가 여부 |
| `DecreasingValidator` | 단조 감소 여부 |
| `OutlierValidator` | IQR 기반 이상치 감지 |
| `ZScoreOutlierValidator` | Z 점수 이상치 감지 |
| `QuantileValidator` | 분위수 경계 검증 |
| `DistributionValidator` | 분포 형태 검증 |
| `KLDivergenceValidator` | KL 발산 임계값 |
| `ChiSquareValidator` | 카이제곱 적합도 검정 |
| `MostCommonValueValidator` | 최빈값 검증 |

---

## 문자열 <span id="string"></span>

문자열 패턴, 형식 및 콘텐츠 유효성 검사.

**하위 모듈:**
- `regex` - 기본 정규식 매칭
- `regex_extended` - 여러 패턴, 부정
- `length` - 문자열 길이 제약
- `format` - 일반적인 형식 검증기
- `json` - JSON 파싱 검증
- `json_schema` - JSON 스키마 유효성 검사
- `charset` - 문자 세트 유효성 검사
- `casing` - 케이스 일관성
- `like_pattern` - SQL LIKE 패턴

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `RegexValidator` | Regex 패턴 매칭 |
| `RegexListValidator` | 여러 패턴 중 하나 이상과 일치 |
| `NotMatchRegexValidator` | 패턴과 일치하지 않아야 함 |
| `NotMatchRegexListValidator` | 패턴과 일치하지 않아야 함 |
| `LengthValidator` | 문자열 길이 제약 조건 |
| `VectorizedFormatValidator` | 기본 벡터화된 형식 검증기 |
| `EmailValidator` | RFC 5322 이메일 형식 |
| `UrlValidator` | URL 형식 유효성 검사 |
| `PhoneValidator` | 전화번호 형식 |
| `UuidValidator` | UUID 형식 (v1-v5) |
| `IpAddressValidator` | IPv4 주소 형식 |
| `Ipv6AddressValidator` | IPv6 주소 형식 |
| `FormatValidator` | 열 이름으로 형식 자동 감지 |
| `JsonParseableValidator` | 유효한 JSON 문자열 |
| `JsonSchemaValidator` | JSON 스키마 유효성 검사 |
| `AlphanumericValidator` | 영문자와 숫자만 허용 |
| `ConsistentCasingValidator` | 대소문자 표기 방식 일관성 |
| `LikePatternValidator` | SQL LIKE 패턴 일치 |
| `NotLikePatternValidator` | SQL LIKE 패턴 제외 |

---

## 날짜 <span id="datetime"></span>

시간 데이터 형식, 범위 및 순서 검증

**하위 모듈:**
- `format` - 날짜/시간 형식 유효성 검사
- `range` - 날짜 범위 유효성 검사
- `order` - 임시 주문
- `timezone` - 시간대 유효성 검사
- `freshness` - 데이터 복구
- `parseable` - 날짜 파싱 검증

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `DateFormatValidator` | 날짜 형식 유효성 검사 |
| `DateBetweenValidator` | 범위 내 날짜 |
| `FutureDateValidator` | 미래 날짜인지 확인합니다. |
| `PastDateValidator` | 과거 날짜인지 확인 |
| `DateOrderValidator` | 시작일 < 종료일 |
| `TimezoneValidator` | 시간대 인식 검증 |
| `RecentDataValidator` | 데이터가 최대 허용 경과 시간 이내인지 확인 |
| `DatePartCoverageValidator` | 날짜 구성 요소별 데이터 포함 여부 |
| `GroupedRecentDataValidator` | 그룹별 데이터 최신성 |
| `DateutilParseableValidator` | dateutil로 해석할 수 있는 날짜인지 확인 |

---

## 집계 <span id="aggregate"></span><span id="집합"></span>

열 수준 통계 집계를 검증합니다.

**하위 모듈:**
- `central` - 평균 및 중앙값 검증
- `spread` - Std, 분산 검증
- `extremes` - 최소, 최대 유효성 검사
- `sum` - 합계 유효성 검사
- `type` - 집계 수준에서 형식 유효성 검사

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `MeanBetweenValidator` | 열의 평균이 지정 범위 안에 있는지 확인 |
| `MedianBetweenValidator` | 열의 중앙값이 지정 범위 안에 있는지 확인 |
| `StdBetweenValidator` | 표준편차가 지정 범위 안에 있는지 확인 |
| `VarianceBetweenValidator` | 분산이 지정 범위 안에 있는지 확인 |
| `MinBetweenValidator` | 열의 최솟값이 지정 범위 안에 있는지 확인 |
| `MaxBetweenValidator` | 열의 최댓값이 지정 범위 안에 있는지 확인 |
| `SumBetweenValidator` | 열의 합이 지정 범위 안에 있는지 확인 |
| `TypeValidator` | 집계 수준에서의 형식 검증 |

---

## Cross_table

여러 테이블 간의 관계를 검증합니다.

**하위 모듈:**
- `row_count` - 행 수 비교
- `aggregate` - 총 비교

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `CrossTableRowCountValidator` | 행 수 비교 |
| `CrossTableRowCountFactorValidator` | 행 수 비율 검증 |
| `CrossTableAggregateValidator` | 집계 비교 |
| `CrossTableDistinctCountValidator` | 고유값 개수 비교 |

---

## 쿼리 <span id="query"></span>

Polars 표현식을 사용한 표현식 기반 유효성 검사.

**하위 모듈:**
- `base` - 기본 쿼리 검증기
- `result` - 쿼리 결과 유효성 검사
- `row_count` - 쿼리 행 수 유효성 검사
- `column` - 쿼리 열 유효성 검사
- `aggregate` - 쿼리 집계 유효성 검사
- `expression` - 사용자 정의 표현 유효성 검사

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `QueryValidator` | 기본 쿼리 검증기 |
| `ExpressionValidator` | Polars 표현 검증 |
| `QueryReturnsSingleValueValidator` | 하나의 값을 반환 |
| `QueryReturnsNoRowsValidator` | 쿼리에서 행 반환 없음 |
| `QueryReturnsRowsValidator` | 쿼리가 한 개 이상의 행을 반환함 |
| `QueryResultMatchesValidator` | 쿼리 결과 일치 |
| `QueryRowCountValidator` | 쿼리 결과 행 수 |
| `QueryRowCountRatioValidator` | 일치하는 행의 비율 |
| `QueryRowCountCompareValidator` | 행 수 비교 |
| `QueryColumnValuesValidator` | 열 값 검증 |
| `QueryColumnUniqueValidator` | 쿼리 열 고유성 |
| `QueryColumnNotNullValidator` | null이 아닌 쿼리 열 |
| `QueryAggregateValidator` | 집계 유효성 검사 |
| `QueryGroupAggregateValidator` | 그룹 집계 유효성 검사 |
| `QueryAggregateCompareValidator` | 집계 비교 |
| `CustomExpressionValidator` | 사용자 정의 표현식 문자열 |
| `ConditionalExpressionValidator` | 조건식 |
| `MultiConditionValidator` | 여러 조건 |
| `RowLevelValidator` | 행 수준 유효성 검사 |

---

## Multi_column

여러 열에 걸쳐 관계를 검증합니다.

**하위 모듈:**
- `base` - 기본 다중 열 검증기
- `arithmetic` - 산술 관계
- `comparison` - 열 비교
- `consistency` - 일관성 패턴
- `statistical` - 통계 관계

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `MultiColumnValidator` | 기본 다중 열 검증기 |
| `ColumnArithmeticValidator` | 산술 관계 |
| `ColumnSumValidator` | 열의 합이 목표값과 일치하는지 검증 |
| `ColumnProductValidator` | 열의 곱이 목표값과 일치하는지 검증 |
| `ColumnDifferenceValidator` | 열 차이 검증 |
| `ColumnRatioValidator` | 열 비율 검증 |
| `ColumnPercentageValidator` | 백분율 검증 |
| `ColumnComparisonValidator` | 열 비교 (>, <, ==) |
| `ColumnChainComparisonValidator` | 열 체인 |
| `ColumnMaxValidator` | 여러 열의 최댓값 |
| `ColumnMinValidator` | 여러 열의 최솟값 |
| `ColumnMeanValidator` | 여러 열의 평균 |
| `ColumnConsistencyValidator` | 일관성 패턴 |
| `ColumnMutualExclusivityValidator` | 결측값이 아닌 값이 최대 한 개 |
| `ColumnCoexistenceValidator` | 모두 결측값이거나 모두 결측값이 아님 |
| `ColumnDependencyValidator` | 함수 종속성 |
| `ColumnImplicationValidator` | A이면 B여야 한다는 조건 검증 |
| `ColumnCorrelationValidator` | 상관 관계 검증 |
| `ColumnCovarianceValidator` | 공분산 검증 |
| `MultiColumnVarianceValidator` | 여러 열의 값으로 분산 계산 |

---

## 표 <span id="table"></span>

테이블 수준 메타데이터 및 속성을 검증합니다.

**하위 모듈:**
- `base` - 기본 테이블 검증기
- `row_count` - 행 수 유효성 검사
- `column_count` - 열 수 유효성 검사
- `freshness` - 데이터 신선도
- `schema` - 스키마 일치
- `size` - 크기 확인

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `TableValidator` | 기본 테이블 검증기 |
| `TableRowCountRangeValidator` | 범위 내의 행 수 |
| `TableRowCountExactValidator` | 정확한 행 수 |
| `TableRowCountCompareValidator` | 참조와 비교 |
| `TableNotEmptyValidator` | 비어 있지 않은 표 |
| `TableColumnCountValidator` | 열 수 검증 |
| `TableRequiredColumnsValidator` | 필요한 열 |
| `TableForbiddenColumnsValidator` | 금지된 열이 없음 |
| `TableFreshnessValidator` | 데이터 신선도 검증 |
| `TableDataRecencyValidator` | 최근 데이터 존재 |
| `TableUpdateFrequencyValidator` | 갱신 빈도 검사 |
| `TableSchemaMatchValidator` | 스키마 일치 스펙 |
| `TableSchemaCompareValidator` | 참조와 비교 |
| `TableColumnTypesValidator` | 열 형식 일치 |
| `TableMemorySizeValidator` | 메모리 크기 범위 |
| `TableRowToColumnRatioValidator` | 행 수와 열 수의 비율 |
| `TableDimensionsValidator` | 표 치수 검증 |

---

## 지리 공간 <span id="geospatial"></span>

지리적 좌표와 공간 데이터를 검증합니다.

**하위 모듈:**
- `base` - Haversine을 사용한 기본 지오 검증기
- `coordinate` - 좌표 검증
- `distance` - 거리 계산
- `boundary` - 경계 상자, 국가

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `GeoValidator` | 기본 지리 공간 검증기 |
| `LatitudeValidator` | 위도 범위(-90~90) |
| `LongitudeValidator` | 경도 범위(-180~180) |
| `CoordinateValidator` | 좌표 쌍 검증 |
| `CoordinateNotNullIslandValidator` | (0, 0) 좌표를 검색합니다. |
| `GeoDistanceValidator` | 좌표쌍 사이의 거리 |
| `GeoDistanceFromPointValidator` | 기준점으로부터의 거리 |
| `GeoBoundingBoxValidator` | 경계 상자 안에 |
| `GeoCountryValidator` | 국가 경계 내에서 |

**상수:**
- `EARTH_RADIUS_KM` = 6371.0
- `EARTH_RADIUS_MILES` = 3958.8

---

## 드리프트 <span id="drift"></span>

참조와 현재 데이터 간의 분포 변경을 감지합니다.

**작동 형태:** `pip install truthound[drift]`

**하위 모듈:**
- `base` - 기본 드리프트 검증기
- `statistical` - KS 테스트, 치 광장, Wasserstein
- `psi` - 모집단 안정성 지수
- `numeric` - 평균, 분산, 분위수 드리프트
- `multi_feature` - 다중 특성 드리프트

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `DriftValidator` | 기본 드리프트 검증기 |
| `ColumnDriftValidator` | 단일 열 드리프트 검증기의 기반 클래스 |
| `KSTestValidator` | Kolmogorov-Smirnov 테스트 결과 |
| `ChiSquareDriftValidator` | 범주형 데이터에 카이제곱 검정 적용 |
| `WassersteinDriftValidator` | 바서슈타인 거리 |
| `PSIValidator` | 모집단 안정성 지수 |
| `CSIValidator` | 특성 안정성 지수 |
| `MeanDriftValidator` | 평균 변경 감지 |
| `VarianceDriftValidator` | 분산 변화 탐지 |
| `QuantileDriftValidator` | 분위수 변화 탐지 |
| `RangeDriftValidator` | 범위 변경 감지 |
| `FeatureDriftValidator` | 여러 특성의 드리프트 |
| `JSDivergenceValidator` | 옌센–섀넌 발산 |

**믹스인:**
- `NumericDriftMixin` - 숫자 드리프트 유틸리티
- `CategoricalDriftMixin` - 범주형 드리프트 유틸리티

---

## 이상 탐지 <span id="anomaly"></span><span id="이례적인"></span>

통계 및 ML 방법을 사용하여 이상값을 감지합니다.

**작동 형태:** `pip install truthound[anomaly]`

**하위 모듈:**
- `base` - 기본 이상 검증기
- `statistical` - IQR, MAD, 그런 브, Tukey
- `multivariate` - Mahalanobis, 타원, PCA
- `ml_based` - Isolation Forest, LOF, SVM, DBSCAN

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `AnomalyValidator` | 기본 이상 검증기 |
| `ColumnAnomalyValidator` | 단일 열 이상 탐지 검증기의 기반 클래스 |
| `IQRAnomalyValidator` | 사분위수 범위(IQR)를 이용하는 방법 |
| `MADAnomalyValidator` | 중앙값 절대 편차 |
| `GrubbsTestValidator` | 단일 이상값에 대한 Grubbs 테스트 |
| `TukeyFencesValidator` | 내부·외부 경계값 |
| `PercentileAnomalyValidator` | 백분위 기반 경계 |
| `MahalanobisValidator` | 다변량 Mahalanobis |
| `EllipticEnvelopeValidator` | 이상치에 강건한 정규분포 적합 |
| `PCAAnomalyValidator` | PCA 재구성 오류 |
| `ZScoreMultivariateValidator` | 여러 열의 Z점수 |
| `IsolationForestValidator` | Isolation Forest |
| `LOFValidator` | 국소 이상치 요인(LOF) |
| `OneClassSVMValidator` | 단일 클래스 SVM |
| `DBSCANAnomalyValidator` | DBSCAN 클러스터링 |

**믹스인:**
- `StatisticalAnomalyMixin` - 통계 방법 유틸리티
- `MLAnomalyMixin` - ML 방법 유틸리티

---

## 참조 <span id="referential"></span>

외래 키 관계 및 계층 무결성을 검증합니다.

**하위 모듈:**
- `base` - 기본 참조 검증기
- `foreign_key` - 외래 키 유효성 검사
- `cascade` - 캐스케이드 무결성
- `orphan` - 부모 레코드를 찾을 수 없는 행 탐지
- `circular` - 원형 참조 감지

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `ReferentialValidator` | 기본 참조 검증기 |
| `MultiTableValidator` | 멀티 테이블 검증 기반 |
| `ForeignKeyValidator` | 외래 키 유효성 검사 |
| `CompositeForeignKeyValidator` | 복합 FK 검증 |
| `SelfReferentialFKValidator` | 자기 참조 FK |
| `CascadeIntegrityValidator` | 캐스케이드 동작 무결성 |
| `CascadeDepthValidator` | 캐스케이드 깊이 제한 |
| `OrphanRecordValidator` | 부모 레코드를 찾을 수 없는 행 탐지 |
| `MultiTableOrphanValidator` | 여러 테이블에서 부모 레코드가 없는 행 검사 |
| `DanglingReferenceValidator` | 대상 레코드가 사라진 참조 감지 |
| `CircularReferenceValidator` | 원형 참조 감지 |
| `HierarchyCircularValidator` | 계층적 사이클 감지 |
| `HierarchyDepthValidator` | 계층적 깊이 제한 |

**데이터 클래스:**
- `ForeignKeyRelation` - FK 관계 정의
- `TableNode` - 테이블 그래프 노드
- `CascadeAction` - 캐스케이드 액션 열거
- `CascadeRule` - 캐스케이드 규칙 정의

---

## 타임시리즈 <span id="timeseries"></span>

시계열 데이터 속성을 검증합니다.

**하위 모듈:**
- `base` - 기본 시계열 검증기
- `gap` - 갭 및 중복 감지
- `monotonic` - 단조성 검증
- `seasonality` - 계절 패턴 감지
- `trend` - 동향 분석
- `completeness` - 시계열의 완전성

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `TimeSeriesValidator` | 기본 시계열 검증기 |
| `ValueTimeSeriesValidator` | 값 기반 시계열 |
| `TimeSeriesGapValidator` | 갭 감지 |
| `TimeSeriesIntervalValidator` | 간격 규칙성 |
| `TimeSeriesDuplicateValidator` | 타임스탬프 중복 감지 |
| `TimeSeriesMonotonicValidator` | 단조성 검증 |
| `TimeSeriesOrderValidator` | 타임스탬프 순서 |
| `SeasonalityValidator` | 계절 패턴 검증 |
| `SeasonalDecompositionValidator` | 분해 검증 |
| `TrendValidator` | 추세 방향 검증 |
| `TrendBreakValidator` | 추세 변화점 탐지 |
| `TimeSeriesCompletenessValidator` | 시계열의 완전성 |
| `TimeSeriesValueCompletenessValidator` | 값의 완전성 |
| `TimeSeriesDateRangeValidator` | 날짜 범위 유효성 검사 |

**열거형 및 데이터 클래스:**
- `TimeFrequency` - 시간 주기(일별, 시간별 등)
- `TimeSeriesStats` - 시계열 통계
- `MonotonicityType` - 단조성 유형
- `SeasonalPeriod` - 계절적 정의
- `TrendDirection` - 트렌드 방향 열거

---

## Business_rule

도메인별 비즈니스 규칙 및 체크섬을 검증합니다.

**하위 모듈:**
- `base` - 기본 비즈니스 규칙 검증기
- `checksum` - Luhn, ISBN, 신용 카드
- `financial` - IBAN, VAT, SWIFT

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `BusinessRuleValidator` | 기본 비즈니스 규칙 검증기 |
| `ChecksumValidator` | 일반 체크섬 검증 |
| `LuhnValidator` | Luhn 알고리즘 (신용 카드) |
| `ISBNValidator` | ISBN 검증 |
| `CreditCardValidator` | 신용카드 번호 유효성 검사 |
| `IBANValidator` | 국제 은행 계좌 번호 |
| `VATValidator` | VAT 번호 유효성 검사 |
| `SWIFTValidator` | SWIFT/BIC 코드 검증 |

---

## 프로파일링 <span id="profiling"></span>

데이터 프로파일링 메트릭 및 분포의 유효성 검사

**하위 모듈:**
- `base` - 베이스 프로파일링 검증기
- `cardinality` - 카디널리티 메트릭스
- `entropy` - 엔트로피 계산
- `frequency` - 값 주파수 분석

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `ProfilingValidator` | 프로파일 검증기 기반 클래스 |
| `CardinalityValidator` | 고유값 개수의 허용 범위 |
| `UniquenessRatioValidator` | 고유성 비율 검증 |
| `EntropyValidator` | 섀넌 엔트로피의 허용 범위 |
| `InformationGainValidator` | 정보 이득 검증 |
| `ValueFrequencyValidator` | 값별 빈도 분포 |
| `DistributionShapeValidator` | 분포 형태 검증 |

**데이터 클래스:**
- `ProfileMetrics` - 프로파일링 메트릭 컨테이너

---

## 지역화 <span id="localization"></span>

국가·지역별 식별자 형식을 검사합니다.

**하위 모듈:**
- `base` - 기본 지역화 검증기
- `korean` - 한국어 형식
- `japanese` - 일본어 형식
- `chinese` - 중국어 형식

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `LocalizationValidator` | 기본 지역화 검증기 |
| `KoreanBusinessNumberValidator` | 한국 사업자등록번호 |
| `KoreanRRNValidator` | 한국 주민등록번호 |
| `KoreanPhoneValidator` | 한국 전화번호 형식 |
| `KoreanBankAccountValidator` | 한국 은행 계좌 |
| `JapanesePostalCodeValidator` | 일본 우편 번호 |
| `JapaneseMyNumberValidator` | 일본 개인번호(마이넘버) |
| `ChineseIDValidator` | 중국 ID 번호 |
| `ChineseUSCCValidator` | 중국 통일사회신용코드(USCC) |

---

## ML_feature

머신러닝 입력 특성의 품질을 검증합니다.

**하위 모듈:**
- `base` - ML 특성 검증기 기반 클래스
- `null_impact` - null 영향 분석
- `scale` - 특성 스케일 검증
- `correlation` - 상관 분석
- `leakage` - 타깃 누출 탐지

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `MLFeatureValidator` | 기본 ML 특성 검증기 |
| `FeatureNullImpactValidator` | Null 값 영향 분석 |
| `FeatureScaleValidator` | 특성 스케일 검증 |
| `FeatureCorrelationMatrixValidator` | 상관 행렬 검증 |
| `TargetLeakageValidator` | 타깃 누출 탐지 |

**열거형 및 데이터 클래스:**
- `ScaleType` - 스케일 타입 (STANDARD, MINMAX 등)
- `FeatureStats` - 특성 통계
- `CorrelationResult` - 상관 관계 결과
- `LeakageResult` - 누설 탐지 결과

---

## 개인정보 <span id="privacy"></span>

개인정보 보호 준수(GDPR, CCPA, LGPD 등) 검증

**하위 모듈:**
- `base` - 기본 개인 정보 보호 검증기
- `gdpr` - GDPR 준수
- `ccpa` - CCPA 준수
- `global_patterns` - 글로벌 개인 정보 보호 패턴

**검증기:**

| 검증기 | 설명 |
|-----------|-------------|
| `PrivacyValidator` | 기본 개인 정보 보호 검증기 |
| `DataRetentionValidator` | 데이터 보존 준수 |
| `ConsentValidator` | 동의 확인 |
| `GDPRComplianceValidator` | GDPR 전체 준수 |
| `GDPRSpecialCategoryValidator` | GDPR 특별 카테고리 데이터 |
| `GDPRDataMinimizationValidator` | 데이터 최소화 원칙 |
| `GDPRRightToErasureValidator` | 삭제권 준수 여부 검증 |
| `CCPAComplianceValidator` | CCPA 전체 준수 |
| `CCPASensitiveInfoValidator` | CCPA 민감 정보 |
| `CCPADoNotSellValidator` | 판매 금지 규정 준수 |
| `CCPAConsumerRightsValidator` | 소비자 권리 검증 |
| `GlobalPrivacyValidator` | 글로벌 개인 정보 보호 패턴 |
| `LGPDComplianceValidator` | 브라질 LGPD 준수 |
| `PIPEDAComplianceValidator` | 캐나다 PIPEDA 준수 |
| `APPIComplianceValidator` | 일본 APPI 준수 |

**열거형 및 데이터 클래스:**
- `PrivacyRegulation` - 규정 유형
- `PIICategory` - PII 카테고리 유형
- `ConsentStatus` - 동의 상태
- `LegalBasis` - 법적 근거 유형
- `PIIFieldDefinition` - PII 필드 정의
- `PrivacyFinding` - 개인 정보 검색 결과

---

## 시간 초과 <span id="timeout"></span>

검증 작업을 위한 분산된 시간 초과 관리.

**주요 구성 요소:**
- `DeadlineContext` - 마감일 전파 컨텍스트
- `TimeoutBudget` - 시간 예산 할당
- `CascadeTimeoutHandler` - 캐스케이딩 타임아웃 관리
- `GracefulDegradation` - 시간 초과 시 대체 동작

[내장 검증기](index.md#20-distributed-timeout) 항목을 참고하세요.

---

## 스트리밍 <span id="streaming"></span>

실시간 스트리밍 데이터 검증.

**주요 구성 요소:**
- `StreamingValidatorMixin` - 스트리밍용 기본 믹스인
- 스트리밍 호환 완전성 검증기
- 스트리밍 호환 범위 검증기

---

## 메모리 <span id="memory"></span>

대용량 데이터 세트에 대한 메모리 효율적인 검증.

**주요 구성 요소:**
- 메모리 인식 처리 알고리즘
- 근사 알고리즘(HyperLogLog, 스트리밍 ECDF)
- 이상치 탐지를 위한 SGD 온라인 학습

---

## 다음 단계

- [내장 검증기 참조](built-in.md) - 자세한 파라미터 레퍼런스
- [사용자 정의 검증기](custom-validators.md) - 직접 검증기 작성
- [보안 기능](security.md) - ReDoS 보호, SQL 주입 예방
- [i18n 지원](i18n.md) - 다국어 오류 메시지
- [성능 최적화](optimization.md) - DAG 실행, 프로파일링
