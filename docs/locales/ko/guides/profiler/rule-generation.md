# 규칙 생성

이 문서에서는 프로파일 결과에서 자동으로 유효성 검사 규칙을 생성하는 시스템에 대해 설명합니다.

## 개요

`src/truthound/profiler/generators/base.py`에 정의된 규칙 생성 시스템은 프로파일 분석 결과에 따라 자동으로 유효성 검사 규칙을 생성합니다.

## RuleCategory

```python
class RuleCategory(str, Enum):
    """Generatable rule categories"""

    SCHEMA = "schema"             # Schema validation (column existence, types)
    COMPLETENESS = "completeness" # Completeness (null ratio)
    UNIQUENESS = "uniqueness"     # Uniqueness (duplicate checking)
    FORMAT = "format"             # Format validation (regex)
    DISTRIBUTION = "distribution" # Distribution validation (range, cardinality)
    PATTERN = "pattern"           # Pattern validation
    TEMPORAL = "temporal"         # Temporal validation
    RELATIONSHIP = "relationship" # Relationship validation
    ANOMALY = "anomaly"           # Anomaly validation
```

## 엄격함 수준

```python
class Strictness(str, Enum):
    """Rule generation strictness"""

    LOOSE = "loose"    # Loose thresholds, fewer rules
    MEDIUM = "medium"  # Balanced default
    STRICT = "strict"  # Strict thresholds, comprehensive rules
```

## GeneratedRule

```python
@dataclass
class GeneratedRule:
    """Generated validation rule"""

    name: str                          # Rule name
    category: RuleCategory             # Rule category
    column: str | None                 # Target column (None = table level)
    validator_class: str                # Validator class name
    parameters: dict[str, Any]         # Validator parameters
    confidence: RuleConfidence         # Confidence level
    description: str                   # Rule description
    severity: str = "high"             # Default severity

    # Metadata
    source: str = "profiler"           # Generation source
    generated_at: datetime = field(default_factory=datetime.now)
```

## RuleConfidence

```python
class RuleConfidence(str, Enum):
    """Rule confidence level"""

    LOW = "low"        # Low confidence (review needed)
    MEDIUM = "medium"  # Medium confidence
    HIGH = "high"      # High confidence
```

## RuleGenerator ABC에서

모든 규칙 생성기의 기본 클래스입니다.

```python
from abc import ABC, abstractmethod

class RuleGenerator(ABC):
    """Rule generator abstract class"""

    @abstractmethod
    def generate(
        self,
        profile: TableProfile,
        strictness: Strictness = Strictness.MEDIUM,
    ) -> list[GeneratedRule]:
        """Generate rules from table profile"""
        ...

    @abstractmethod
    def generate_for_column(
        self,
        column_profile: ColumnProfile,
        strictness: Strictness = Strictness.MEDIUM,
    ) -> list[GeneratedRule]:
        """Generate rules from column profile"""
        ...
```

## 내장 규칙 생성기

### SchemaRuleGenerator

스키마 유효성 검사 규칙을 생성합니다.

```python
from truthound.profiler.generators import SchemaRuleGenerator

generator = SchemaRuleGenerator()
rules = generator.generate(profile, Strictness.STRICT)

# Generated rules:
# - Column existence validation
# - Data type validation
# - Nullable validation
```

### CompletenessRuleGenerator

완전성 검증 규칙을 생성합니다.

```python
from truthound.profiler.generators import CompletenessRuleGenerator

generator = CompletenessRuleGenerator()
rules = generator.generate(profile)

# Generated rules:
# - Maximum null ratio
# - NotNull constraint (for columns with no nulls)
```

### UniquenessRuleGenerator

고유성 검증 규칙을 생성합니다.

```python
from truthound.profiler.generators import UniquenessRuleGenerator

generator = UniquenessRuleGenerator()
rules = generator.generate(profile)

# Generated rules:
# - Unique constraint (100% unique ratio)
# - Primary Key candidates
```

### PatternRuleGenerator

패턴 유효성 검사 규칙을 생성합니다.

```python
from truthound.profiler.generators import PatternRuleGenerator

generator = PatternRuleGenerator()
rules = generator.generate(profile)

# Generated rules:
# - Email format validation
# - Phone number format validation
# - Custom pattern validation
```

### DistributionRuleGenerator

분포 검증 규칙을 생성합니다.

```python
from truthound.profiler.generators import DistributionRuleGenerator

generator = DistributionRuleGenerator()
rules = generator.generate(profile)

# Generated rules:
# - Range validation (min/max)
# - Allowed values validation (categorical)
# - Cardinality validation
```

## 통합 규칙 생성

네이티브 `generate_suite`는 복원한 사전을 포함해 불완전한 프로파일에
`IncompleteProfileError`를 발생시킵니다. 선택한 생성기가 실패하면 원래 예외 본문을
포함하지 않는 `ProfilerError`를 발생시키며 해당 생성기를 조용히 누락하지 않습니다.
생성 전에 `profile.complete`와 테이블·컬럼의 `execution_issues`를 확인합니다.

```python
from truthound.profiler import generate_suite, Strictness

# Generate rule suite from profile
suite = generate_suite(
    profile,
    strictness=Strictness.STRICT,
    include_categories=["schema", "completeness"],  # Categories to include
    exclude_categories=["anomaly"],                  # Categories to exclude
)

# Review rules
for rule in suite.rules:
    print(f"{rule.name}: {rule.validator_class}")
    print(f"  Column: {rule.column}")
    print(f"  Confidence: {rule.confidence}")
```

## 미리 설정

| 프리셋 | 설명 |
|--------|-------------|
| `default` | 균형 규칙(balanced rules) |
| `strict` | 엄격한 규칙(Strict Rules) |
| `loose` | 개발/테스트(룰을 느슨하게 함) |
| `minimal` | 필수 규칙만 |
| `comprehensive` | 가능한 규칙 |
| `ci_cd` | CI/CD 파이프라인 최적화 |
| `schema_only` | 스키마 유효성 검사만 |
| `format_only` | 형식/패턴 유효성 검사만 |

```python
from truthound.profiler import generate_suite

from truthound.profiler.suite_config import SuiteGeneratorConfig

config = SuiteGeneratorConfig.from_preset("ci_cd")
suite = generate_suite(
    profile, strictness=config.strictness,
    include_categories=config.categories.include or None,
    exclude_categories=config.categories.exclude or None,
    min_confidence=config.confidence.min_level,
    name=config.name,
)
```

## 규칙 내보내기

### YAML 형식

```python
from truthound.profiler.generators import save_suite

save_suite(suite, "rules.yaml", format="yaml")
```

```yaml
# rules.yaml
version: "1.0"
rules:
  - name: email_not_null
    category: completeness
    column: email
    validator: NotNullValidator
    parameters: {}
    severity: high

  - name: age_range
    category: distribution
    column: age
    validator: BetweenValidator
    parameters:
      min_value: 0
      max_value: 120
    severity: medium
```

### JSON 형식

```python
save_suite(suite, "rules.json", format="json")
```

### 파이썬 형식

```python
save_suite(suite, "rules.py", format="python")
```

```python
# rules.py
from truthound import Suite, NotNullValidator, BetweenValidator

suite = Suite(
    validators=[
        NotNullValidator(columns=["email"]),
        BetweenValidator(columns=["age"], min_value=0, max_value=120),
    ]
)
```

## 사용자 정의 규칙 생성기

```python
from truthound.profiler.generators import RuleGenerator, GeneratedRule

class MyCustomGenerator(RuleGenerator):
    """Custom rule generator"""

    def generate(
        self,
        profile: TableProfile,
        strictness: Strictness = Strictness.MEDIUM,
    ) -> list[GeneratedRule]:
        rules = []

        for col in profile.columns:
            if col.name.endswith("_id"):
                rules.append(
                    GeneratedRule(
                        name=f"{col.name}_unique",
                        category=RuleCategory.UNIQUENESS,
                        column=col.name,
                        validator_class="UniqueValidator",
                        parameters={},
                        confidence=RuleConfidence.HIGH,
                        description=f"{col.name} must be unique",
                    )
                )

        return rules

    def generate_for_column(self, column_profile, strictness):
        return []  # Generate only at table level
```

## 규칙 생성 레지스트리

```python
from truthound.profiler.generators import GeneratorRegistry

# Register custom generator
GeneratorRegistry.register("custom", MyCustomGenerator)

# Retrieve registered generator
generator = GeneratorRegistry.get("schema")

# Generate rules with all generators
all_rules = GeneratorRegistry.generate_all(profile, Strictness.MEDIUM)
```

## CLI 사용법

```bash
# Generate rules from profile
th generate-suite profile.json -o rules.yaml

# Profile and generate rules at once
th quick-suite data.csv -o rules.yaml

# Specify strictness
th quick-suite data.csv -o rules.yaml --strictness strict

# Use preset
th quick-suite data.csv -o rules.yaml --preset ci_cd

# Filter categories
th quick-suite data.csv -o rules.yaml --include schema,completeness
```

## 다음 단계

- [품질 점수](quality-scoring.md) - 생성된 규칙의 품질 평가
- [임계값 조정](threshold-tuning.md) - 자동 임계값 조정
