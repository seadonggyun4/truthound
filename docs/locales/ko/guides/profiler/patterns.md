# 패턴 매칭

이 문서는 Polars 기본 패턴 매칭 시스템을 설명합니다.

## 개요

`src/truthound/profiler/native_patterns.py`에서 구현된 패턴 매칭 시스템은 고성능 패턴 검출을 위해 Polars' 벡터화된 `str.contains()` 연산들을 사용한다.

## PatternSpec

패턴 사양을 정의하기 위한 데이터 클래스입니다.

```python
@dataclass
class PatternSpec:
    """Pattern specification definition"""

    name: str                      # Pattern name (e.g., "email", "phone")
    regex: str                     # Regular expression pattern
    data_type: DataType            # Data type to infer upon matching
    priority: int = 0              # Priority (higher values match first)
    examples: list[str] = field(default_factory=list)  # Example values
    description: str = ""          # Pattern description
    category: str = "general"      # Pattern category
```

## PatternBuilder

유창한 API를 사용한 패턴 정의.

```python
from truthound.profiler.native_patterns import PatternBuilder

# Create pattern using fluent style
pattern = (
    PatternBuilder("korean_mobile")
    .regex(r"^01[0-9]-?[0-9]{3,4}-?[0-9]{4}$")
    .data_type(DataType.KOREAN_PHONE)
    .priority(100)
    .examples(["010-1234-5678", "01012345678"])
    .description("Korean mobile phone number")
    .category("korean")
    .build()
)
```

## NativePatternMatcher

네이티브 Polars 작업을 사용하는 패턴 매칭기.

```python
from truthound.profiler.native_patterns import NativePatternMatcher

# Create matcher
matcher = NativePatternMatcher()

# Match patterns in column
results = matcher.match(lf, "email_column")

for result in results:
    print(f"Pattern: {result.pattern_name}")
    print(f"Match ratio: {result.match_ratio:.2%}")
    print(f"Data type: {result.data_type}")
```

### 내부 구현

```python
class NativePatternMatcher:
    """Polars native pattern matcher"""

    def match(self, lf: pl.LazyFrame, column: str) -> list[PatternMatch]:
        """
        Perform high-performance pattern matching using
        Polars' vectorized str.contains()
        """
        col = pl.col(column)

        for pattern in self._patterns:
            # Native Polars operation (no map_elements)
            match_expr = col.str.contains(pattern.regex)
            match_count = match_expr.sum()
            # ...
```

## 내장 패턴

### 일반 패턴

| 패턴 이름 | 데이터 형식 | 설명 |
|--------------|-----------|-------------|
| `email` | `EMAIL` | 이메일 주소 |
| `url` | `URL` | URL/URI를 확인하십시오 |
| `uuid` | `UUID` | UUID (v1-v5)에서 |
| `ip_address` | `IP_ADDRESS` | IPv4/IPv6를 지원합니다 |
| `phone` | `PHONE` | 국제 전화 번호 |
| `date_iso` | `DATE` | ISO 8601 날짜 |
| `datetime_iso` | `DATETIME` | ISO 8601 날짜 |
| `json` | `JSON` | JSON 객체/배열 |
| `currency` | `CURRENCY` | 지금 예약 |
| `percentage` | `PERCENTAGE` | 백분율 |

### 한국어-특정 패턴

| 패턴 이름 | 데이터 형식 | 설명 |
|--------------|-----------|-------------|
| `korean_rrn` | `KOREAN_RRN` | 주민등록번호 |
| `korean_phone` | `KOREAN_PHONE` | 한국 전화번호 |
| `korean_mobile` | `KOREAN_PHONE` | 한국 휴대폰 번호 |
| `korean_business_number` | `KOREAN_BUSINESS_NUMBER` | 사업자 등록번호 |

## 패턴 레지스트리

```python
from truthound.profiler.native_patterns import PatternRegistry

# Retrieve default patterns
email_pattern = PatternRegistry.get("email")

# Retrieve patterns by category
korean_patterns = PatternRegistry.get_by_category("korean")

# Register custom patterns
PatternRegistry.register(
    PatternSpec(
        name="custom_id",
        regex=r"^[A-Z]{2}\d{6}$",
        data_type=DataType.IDENTIFIER,
        priority=50,
        examples=["AB123456"],
        description="Company-specific ID format",
    )
)

# Remove pattern
PatternRegistry.unregister("custom_id")
```

## PatternMatch 검색 결과

```python
@dataclass
class PatternMatch:
    """Pattern matching result"""

    pattern_name: str       # Matched pattern name
    regex: str              # Regular expression used
    data_type: DataType     # Inferred data type
    match_count: int        # Number of matched rows
    total_count: int        # Total rows (excluding null)
    match_ratio: float      # Match ratio (0.0-1.0)
    confidence: float       # Confidence level
    sample_matches: list[str]  # Sample matched values
```

## 우선순위 기반 매칭

여러 패턴이 일치하면 우선순위에 따라 결과가 반환됩니다.

```python
# Priority example
patterns = [
    PatternSpec("korean_mobile", ..., priority=100),  # Checked first
    PatternSpec("phone", ..., priority=50),           # General phone number
    PatternSpec("numeric", ..., priority=10),         # Numeric
]

# Korean mobile numbers match before general phone numbers
```

## 성능 최적화

### 벡터화된 작업

```python
# Internal implementation - no Python callbacks
def _count_matches(self, lf: pl.LazyFrame, column: str, pattern: str) -> int:
    return (
        lf.select(
            pl.col(column)
            .str.contains(pattern)  # Polars native
            .sum()
        )
        .collect()
        .item()
    )
```

### 샘플링과 결합

```python
from truthound.profiler.native_patterns import NativePatternMatcher
from truthound.profiler.sampling import Sampler, SamplingConfig

# Sample from large data then perform pattern matching
sampler = Sampler(SamplingConfig(max_rows=10_000))
sampled_result = sampler.sample(lf)

matcher = NativePatternMatcher()
patterns = matcher.match(sampled_result.data.lazy(), "email")
```

## CLI 사용법

```bash
# Profile with pattern detection
th profile data.csv --include-patterns

# Disable pattern detection
th profile data.csv --no-patterns

# Pattern detection for specific columns only
th profile data.csv --pattern-columns email,phone
```

## 사용자 정의 패턴 파일

사용자 지정 패턴은 YAML 형식으로 정의할 수 있습니다.

```yaml
# custom_patterns.yaml
patterns:
  - name: employee_id
    regex: "^EMP\\d{5}$"
    data_type: identifier
    priority: 80
    examples:
      - EMP00001
      - EMP12345
    description: Employee ID

  - name: product_sku
    regex: "^[A-Z]{3}-\\d{4}-[A-Z]$"
    data_type: identifier
    priority: 70
    examples:
      - ABC-1234-X
    description: Product SKU
```

```python
from truthound.profiler.native_patterns import load_patterns_from_yaml

# Load custom patterns
patterns = load_patterns_from_yaml("custom_patterns.yaml")
PatternRegistry.register_all(patterns)
```

## 다음 단계

- [규칙 생성](rule-generation.md) - 감지된 패턴으로부터 유효성 검사 규칙 생성
- [ML 추론](ml-inference.md) - ML 기반 타입 추론
