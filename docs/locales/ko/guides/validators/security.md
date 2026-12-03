# 보안 가이드

Truthound은 검증자 실행 중에 보안 위협을 방지하기 위한 포괄적인 보안 기능을 제공합니다.

## 개요

보안 모듈 아키텍처:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Security Module                              │
└─────────────────────────────────────────────────────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
┌───────────────────────────────┐   ┌───────────────────────────────────────┐
│      SQL Injection Prevention  │   │          ReDoS Protection              │
├───────────────────────────────┤   ├───────────────────────────────────────┤
│ • Query Validator             │   │ • Static Analyzer                     │
│ • Parameterized Query         │   │ • ML Pattern Analyzer                 │
│ • Whitelist Validator         │   │ • Pattern Optimizer                   │
│ • Security Policy             │   │ • CVE Database                        │
│ • Audit Logger                │   │ • CPU Monitor                         │
└───────────────────────────────┘   │ • Profiler                            │
                                    │ • RE2 Engine                          │
                                    └───────────────────────────────────────┘
```

---

## 1. SQL 주입 방지

SQL 데이터 소스 검증 중 주입 공격을 방지합니다.

### SecurityLevel

| 수준 | 설명 |
|-------|-------------|
| `STRICT` | 최대 보안, 최소 허용된 작업 |
| `STANDARD` | 균형 잡힌 보안(기본값) |
| `PERMISSIVE` | 신뢰할 수 있는 환경을 위한 보안 강화 |

### SecurityPolicy

```python
from truthound.validators.security import (
    SecurityPolicy,
    SecurityLevel,
    SQLQueryValidator,
)

# Preset policies
strict_policy = SecurityPolicy.strict()
standard_policy = SecurityPolicy.standard()
permissive_policy = SecurityPolicy.permissive()

# Custom policy
policy = SecurityPolicy(
    level=SecurityLevel.STANDARD,
    max_query_length=10000,           # Maximum query length
    max_identifier_length=128,        # Maximum identifier length

    # Structural permissions
    allow_joins=True,                 # Allow JOIN
    allow_subqueries=True,            # Allow subqueries
    allow_aggregations=True,          # Allow aggregate functions
    allow_window_functions=True,      # Allow window functions
    allow_cte=True,                   # Allow WITH clause
    allow_union=False,                # Block UNION (injection vector)

    # Allowed statement types
    allowed_statements={"SELECT", "WITH"},

    # Blocked patterns (regex)
    blocked_patterns=[r"xp_cmdshell", r"sp_executesql"],

    # Blocked functions
    blocked_functions=[
        "SLEEP",
        "BENCHMARK",
        "LOAD_FILE",
        "INTO OUTFILE",
        "INTO DUMPFILE",
    ],

    # Whitelist (empty allows all)
    allowed_tables={"orders", "customers"},
    allowed_columns={"id", "name", "amount"},

    # Violation callback
    on_violation=lambda name, matched: print(f"Violation: {name}"),
)
```

### SQLQueryValidator

```python
from truthound.validators.security import (
    SQLQueryValidator,
    validate_sql_query,
    SQLInjectionError,
    QueryValidationError,
)

# Create validator
validator = SQLQueryValidator(policy=policy)

# Validate query
try:
    validator.validate("SELECT * FROM orders WHERE amount > 100")
    print("Query is safe")
except SQLInjectionError as e:
    print(f"Injection detected: {e.pattern}")
except QueryValidationError as e:
    print(f"Validation failed: {e}")

# Convenience function
validate_sql_query(
    "SELECT id, amount FROM orders",
    allowed_tables=["orders", "customers"],
)
```

### 위험 패턴 감지

내장 위험 패턴 레지스트리:

| 분류 | 패턴 | 심각도 |
|----------|---------|----------|
| DDL | `CREATE`, `ALTER`, `DROP`, `TRUNCATE` | HIGH |
| DCL | `GRANT`, `REVOKE`, `DENY` | HIGH |
| DML 수정 | `INSERT`, `UPDATE`, `DELETE` | HIGH |
| 실행 | `EXEC`, `EXECUTE`, `CALL` | HIGH |
| 파일 | `LOAD_FILE`, `INTO OUTFILE` | HIGH |
| 쌓인 쿼리 | `; SELECT`, `; DROP` | HIGH |
| UNION 주입 | `UNION SELECT` | MEDIUM |
| 시간 기반 | `SLEEP`, `WAITFOR DELAY`, `BENCHMARK` | HIGH |
| 오류 기반 | `EXTRACTVALUE`, `UPDATEXML` | MEDIUM |
| 부울 기반 | `OR 1=1`, `AND '1'='1'` | HIGH |
| 설명 | `--`, `/* */` | 낮은 중간 |

### SecureSQLBuilder

보안 쿼리를 구축하기 위한 유창한 인터페이스:

```python
from truthound.validators.security import (
    SecureSQLBuilder,
    ParameterizedQuery,
)

builder = SecureSQLBuilder(
    allowed_tables=["orders", "customers"],
    policy=SecurityPolicy.standard(),
)

# Build query
query = (
    builder
    .select("orders", ["id", "amount", "status"])
    .join("customers", "orders.customer_id = customers.id")
    .where("amount > :min_amount")
    .where("status = :status")
    .group_by("status")
    .having("COUNT(*) > :min_count")
    .order_by("amount", desc=True)
    .limit(100)
    .offset(0)
    .build({
        "min_amount": 100,
        "status": "pending",
        "min_count": 5,
    })
)

# Execute with Polars SQL context
import polars as pl
ctx = pl.SQLContext()
ctx.register("orders", orders_lf)
ctx.register("customers", customers_lf)

result = builder.execute(ctx, query)
```

### ParameterizedQuery

```python
from truthound.validators.security import ParameterizedQuery

query = ParameterizedQuery(
    template="SELECT * FROM orders WHERE amount > :min_amount AND status = :status",
    parameters={"min_amount": 100, "status": "pending"},
)

# Render (escape values)
rendered = query.render()
# SELECT * FROM orders WHERE amount > 100 AND status = 'pending'
```

지원 유형 및 탈출:

| 유형 | 탈출 |
|------|----------|
| `None` | `NULL` |
| `bool` | `TRUE`/`FALSE` |
| `int`, `float` | 현재 위치 |
| `str` | 견적, `'` → `''` |
| `list`, `tuple` | `(val1, val2, ...)` |

### SchemaWhitelist

```python
from truthound.validators.security import (
    SchemaWhitelist,
    WhitelistValidator,
)

# Define schema whitelist
whitelist = SchemaWhitelist()
whitelist.add_table("orders", ["id", "customer_id", "amount", "status"])
whitelist.add_table("customers", ["id", "name", "email"])

# Validate table/column
whitelist.validate_table("orders")  # OK
whitelist.validate_column("orders", "amount")  # OK
whitelist.validate_column("orders", "password")  # QueryValidationError

# Validate query
validator = WhitelistValidator(whitelist)
validator.validate_query("SELECT id, amount FROM orders")  # OK
validator.validate_query("SELECT password FROM users")  # Error
```

### SecureQueryMixin

검증기에서 보안 쿼리 실행:

```python
from truthound.validators.security import SecureQueryMixin
from truthound.validators.base import Validator

class MyValidator(Validator, SecureQueryMixin):
    def __init__(self):
        super().__init__()
        self.set_security_policy(SecurityPolicy.strict())

    def validate(self, lf):
        # Build secure query
        query = self.build_secure_query(
            table="data",
            columns=["id", "value"],
            where="value > :threshold",
            parameters={"threshold": 100},
            allowed_tables=["data"],
        )

        # Execute secure query
        result = self.execute_secure_query(lf, query, table_name="data")
        return self.process_result(result)
```

### QueryAuditLogger

쿼리 실행 감사 로깅:

```python
from truthound.validators.security import QueryAuditLogger

logger = QueryAuditLogger(
    max_entries=10000,
    log_full_queries=False,  # Mask values
    python_logger=logging.getLogger("sql_audit"),
)

# Log query
logger.log_query(
    query="SELECT * FROM users WHERE email = 'test@example.com'",
    success=True,
    user="admin",
    context={"source": "api"},
)

# Query audit
recent = logger.get_recent(100)
failures = logger.get_failures(50)
by_hash = logger.get_by_hash("abc123...")

# Statistics
stats = logger.get_stats()
# {
#   "total_queries": 1000,
#   "successful": 950,
#   "failed": 50,
#   "success_rate": 0.95,
#   "unique_queries": 120,
# }

# Export to file
logger.export_to_file("audit.log")
```

---

## 2. ReDoS 보호

정규식 서비스 거부(ReDoS) 공격을 방지합니다.

### ReDoSRisk

| 수준 | 설명 |
|-------|-------------|
| `NONE` | 알려진 취약점이 없음 |
| `LOW` | 최소한의 걱정, 대부분 안전 |
| `MEDIUM` | 위험 요소, 경고 |
| `HIGH` | 위험한 패턴 감지, 사용 방지 |
| `CRITICAL` | 알려진 ReDoS 패턴, 거부 |

### SafeRegexConfig

```python
from truthound.validators.security import (
    SafeRegexConfig,
    RegexSafetyChecker,
    check_regex_safety,
)

# Presets
strict_config = SafeRegexConfig.strict()    # For untrusted patterns
lenient_config = SafeRegexConfig.lenient()  # For trusted patterns

# Custom configuration
config = SafeRegexConfig(
    max_pattern_length=1000,      # Maximum pattern length
    max_groups=20,                # Maximum capture groups
    max_quantifier_range=100,     # Maximum {n,m} range
    max_alternations=50,          # Maximum alternation branches
    max_nested_depth=10,          # Maximum nesting depth
    allow_backreferences=False,   # Allow backreferences
    allow_lookaround=True,        # Allow lookahead/lookbehind
    timeout_seconds=1.0,          # Matching timeout
    max_input_length=100_000,     # Maximum input length
)
```

### RegexComplexityAnalyzer

위험한 패턴을 감지하는 정적 분석:

```python
from truthound.validators.security import (
    RegexComplexityAnalyzer,
    analyze_regex_complexity,
)

analyzer = RegexComplexityAnalyzer(config)
result = analyzer.analyze(r"(a+)+b")

print(result.risk_level)          # ReDoSRisk.CRITICAL
print(result.complexity_score)    # High score
print(result.dangerous_constructs)  # ["nested_quantifiers"]
print(result.is_safe)             # False
print(result.recommendation)      # Safe alternative suggestion

# Convenience function
result = analyze_regex_complexity(r"(a+)+b")
```

### 위험 한 패턴 이 감지 되다

| 패턴 | 이름 | 위험 | 설명 |
|---------|------|------|-------------|
| `(a+)+` | nested_quantifiers | CRITICAL | 지수 역추적 |
| `(a+){2,}` | nested_quantifiers_bounded | CRITICAL | 반복 횟수에 상한이 있는 중첩 수량자 |
| `((a)+)+` | deeply_nested_quantifiers | CRITICAL | 깊이 중첩된 |
| `(a\|b)+` | alternation_with_quantifier | HIGH | 양자화와의 변화 |
| `\1+` | quantified_backreference | HIGH | 정량화된 역참조 |
| `.*.*` | adjacent_quantifiers | MEDIUM | 인접한 정량기 |
| `(a\|b\|c\|...)+` | long_alternation_chain | MEDIUM | 긴 교대 체인 |
| `.+.` | greedy_dot_conflict | MEDIUM | 탐욕 스러운 분쟁 |

### RegexSafetyChecker

```python
from truthound.validators.security import (
    RegexSafetyChecker,
    check_regex_safety,
)

checker = RegexSafetyChecker(config)

# Safety check
is_safe, result = checker.check(r"^[a-z]+$")
if not is_safe:
    print(f"Unsafe: {result.dangerous_constructs}")

# Convenience function
is_safe, result = check_regex_safety(r"(a+)+b")
```

### SafeRegexExecutor

timeout을 통한 안전한 정규식 실행:

```python
from truthound.validators.security import (
    SafeRegexExecutor,
    create_safe_regex,
    safe_match,
    safe_search,
)

# Create safe regex
executor = create_safe_regex(r"^[a-z]+$", config)

# Safe matching (with timeout)
match = executor.match("hello")
match = executor.search("test string")
matches = executor.findall("hello world")

# Convenience functions
match = safe_match(r"^[a-z]+$", "hello")
match = safe_search(r"[0-9]+", "test123")
```

### ML 기반 위험 예측

기계 학습을 사용하여 ReDoS 위험 예측 :

```python
from truthound.validators.security import (
    MLPatternAnalyzer,
    predict_redos_risk,
    FeatureExtractor,
)

# ML analyzer
analyzer = MLPatternAnalyzer()
result = analyzer.analyze(r"(a+)+b")

print(result.risk_probability)  # 0.95
print(result.confidence)        # 0.87
print(result.features)          # Extracted features

# Convenience function
risk_level = predict_redos_risk(r"(a+)+b")
```

### PatternOptimizer

위험한 패턴을 안전하게 최적화:

```python
from truthound.validators.security import (
    PatternOptimizer,
    optimize_pattern,
    OptimizationRule,
)

optimizer = PatternOptimizer()
result = optimizer.optimize(r"(a+)+b")

print(result.original_pattern)    # (a+)+b
print(result.optimized_pattern)   # a+b
print(result.rules_applied)       # Applied rules
print(result.is_equivalent)       # Equivalence status

# Convenience function
optimized = optimize_pattern(r"(a+)+b")
```

### CVE 데이터베이스

알려진 취약한 패턴 데이터베이스:

```python
from truthound.validators.security import (
    CVEDatabase,
    check_cve_vulnerability,
    CVEEntry,
)

db = CVEDatabase()

# CVE check
result = db.check(r"(a+)+b")
if result.is_vulnerable:
    print(f"CVE: {result.cve_id}")
    print(f"Severity: {result.severity}")
    print(f"Description: {result.description}")

# Convenience function
result = check_cve_vulnerability(r"pattern")
```

### CPU 모니터링

런타임 리소스 모니터링:

```python
from truthound.validators.security import (
    CPUMonitor,
    execute_with_monitoring,
    ResourceLimits,
)

limits = ResourceLimits(
    max_cpu_percent=50.0,
    max_memory_mb=100,
    max_time_seconds=1.0,
)

monitor = CPUMonitor(limits)

# Execute with monitoring
result = execute_with_monitoring(
    lambda: re.match(pattern, input_text),
    monitor=monitor,
)

if result.timed_out:
    print(f"Timeout after {result.elapsed_seconds}s")
print(f"CPU: {result.cpu_percent}%")
print(f"Memory: {result.memory_mb}MB")
```

### 패턴 프로파일링

Regex 성능 프로파일링:

```python
from truthound.validators.security import (
    PatternProfiler,
    profile_pattern,
    BenchmarkConfig,
)

config = BenchmarkConfig(
    iterations=1000,
    input_sizes=[100, 1000, 10000],
    timeout_per_iteration=0.1,
)

profiler = PatternProfiler(config)
result = profiler.profile(r"^[a-z]+$")

print(result.mean_time_ms)
print(result.std_time_ms)
print(result.complexity_class)  # O(n), O(n^2), O(2^n)
print(result.backtrack_count)

# Convenience function
result = profile_pattern(r"pattern")
```

### RE2 엔진

선형 시간 보장 엔진 (google-re2 필요) :

```python
from truthound.validators.security import (
    RE2Engine,
    safe_match_re2,
    safe_search_re2,
    is_re2_available,
    check_re2_compatibility,
)

# Check RE2 availability
if is_re2_available():
    # Compatibility check
    compatible, reason = check_re2_compatibility(r"pattern")
    if not compatible:
        print(f"Not compatible: {reason}")

    # Use RE2 engine
    engine = RE2Engine()
    match = engine.match(r"^[a-z]+$", "hello")

    # Convenience functions
    match = safe_match_re2(r"^[a-z]+$", "hello")
    match = safe_search_re2(r"[0-9]+", "test123")
```

RE2에서 지원하지 않는 기능:
- 백 참조 (`\1`, `\2`, ...)
- Lookahead (`(?=...)`, `(?!...)`)에서 사용 가능
- 후방 탐색(`(?<=...)`, `(?<!...)`)
- 조건부 패턴
- 원자 그룹

---

## 3. 통합 사용법

### 검증기에 보안 적용

```python
from truthound.validators.base import Validator
from truthound.validators.security import (
    SecureQueryMixin,
    SecurityPolicy,
    RegexSafetyChecker,
    SafeRegexConfig,
)

class SecurePatternValidator(Validator, SecureQueryMixin):
    def __init__(self, pattern: str):
        super().__init__()
        self.set_security_policy(SecurityPolicy.strict())

        # Pattern safety check
        checker = RegexSafetyChecker(SafeRegexConfig.strict())
        is_safe, result = checker.check(pattern)
        if not is_safe:
            raise ValueError(
                f"Unsafe pattern: {result.dangerous_constructs}"
            )

        self.pattern = pattern

    def validate(self, lf):
        # Use secure queries and patterns
        ...
```

### Enterprise SDK와의 통합

```python
from truthound.validators.sdk.enterprise import EnterpriseSDKManager

manager = EnterpriseSDKManager()

# Execute with security features included
result = await manager.execute_validator(
    validator_class=SecurePatternValidator,
    data=my_dataframe,
)
```

---

## 다음 단계

- [엔터프라이즈 SDK](enterprise-sdk.md) - 샌드박스, 서명, 라이센스
- [사용자 정의 검증기](custom-validators.md) - SDK 기본 사용
- [내장 검증기](built-in.md) - 289 내장 검증기 참조
