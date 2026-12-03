# 스키마

데이터 유효성 검사를 위한 스키마 정의 클래스입니다.

## 스키마 클래스

데이터에서 배운 열 스키마용 컨테이너입니다.

### 정의

```python
from truthound.schema import Schema

@dataclass
class Schema:
    """Complete schema for a dataset."""

    columns: dict[str, ColumnSchema]  # Column name -> schema mapping
    row_count: int | None = None
    version: str = "1.0"
```

### 클래스 메서드

#### `Schema.load()`

YAML 파일에서 스키마를 불러옵니다.

```python
@classmethod
def load(cls, path: str | Path) -> Schema:
    """Load schema from YAML file."""
```

**예:**

```python
schema = Schema.load("schema.yaml")
```

#### `Schema.from_dict()`

사전에서 스키마를 만듭니다.

```python
@classmethod
def from_dict(cls, data: dict) -> Schema:
    """Create schema from dictionary."""
```

**예:**

```python
schema = Schema.from_dict({
    "version": "1.0",
    "row_count": 1000,
    "columns": {
        "id": {"name": "id", "dtype": "Int64", "nullable": False, "unique": True},
        "email": {"name": "email", "dtype": "String", "pattern": r"^[\w.+-]+@[\w-]+\.[\w.-]+$"},
    }
})
```

### 인스턴스 메서드

#### `Schema.save()`

스키마를 YAML 파일에 저장합니다.

```python
def save(self, path: str | Path) -> None:
    """Save schema to YAML file."""
```

**예:**

```python
schema.save("schema.yaml")
```

#### `Schema.to_dict()`

스키마를 사전으로 변환합니다.

```python
def to_dict(self) -> dict:
    """Convert to dictionary."""
```

#### `Schema.get_column_names()`

열 이름 목록을 가져옵니다.Gets list of column names.

```python
def get_column_names(self) -> list[str]:
    """Get list of column names."""
```

### 하위 스크립트 접근

```python
# Access column schema by name
col_schema = schema["email"]

# Check if column exists
if "email" in schema:
    print("Email column exists")

# Iterate over column names
for col_name in schema:
    print(col_name)
```

---

## ColumnSchema 클래스

단일 열에 대한 정의.

### 정의

```python
from truthound.schema import ColumnSchema

@dataclass
class ColumnSchema:
    """Schema definition for a single column."""

    name: str
    dtype: str
    nullable: bool = True
    unique: bool = False

    # Constraints
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: list[Any] | None = None
    pattern: str | None = None  # Regex pattern for strings
    min_length: int | None = None
    max_length: int | None = None

    # Statistics (learned from data)
    null_ratio: float | None = None
    unique_ratio: float | None = None
    mean: float | None = None
    std: float | None = None
    quantiles: dict[str, float] | None = None
```

### 필드

| 필드 | 유형 | 기본값 | 설명 |
|-------|------|---------|-------------|
| `name` | `str` | 필수 | 열 이름 |
| `dtype` | `str` | 필수 | 데이터 형식 (e.g., "Int64", "String") |
| `nullable` | `bool` | `True` | 결측값 허용 |
| `unique` | `bool` | `False` | 값은 고유해야 합니다. |
| `min_value` | `float` | `None` | 최소값 (숫자) |
| `max_value` | `float` | `None` | 최대값 (숫자) |
| `allowed_values` | `list` | `None` | 유효한 값 (카테고리) |
| `pattern` | `str` | `None` | 일치할 정규식 패턴 |
| `min_length` | `int` | `None` | 최소 문자열 길이 |
| `max_length` | `int` | `None` | 최대 문자열 길이 |
| `null_ratio` | `float` | `None` | null 값의 비율 (배움) |
| `unique_ratio` | `float` | `None` | 고유 값의 비율 (학습) |
| `mean` | `float` | `None` | 평균값 (숫자, 학습) |
| `std` | `float` | `None` | 표준 편차(숫자, 학습) |
| `quantiles` | `dict` | `None` | Quantiles {"25%", "50%", "75%"} (학습됨) |

### 지원되는 데이터 유형

| 유형 | 설명 |
|------|-------------|
| `Int8`, `Int16`, `Int32`, `Int64` | 부호있는 정수 |
| `UInt8`, `UInt16`, `UInt32`, `UInt64` | 부호 없는 정수 |
| `Float32`, `Float64` | 부동 소수점 |
| `String`, `Utf8` | UTF-8 문자열 |
| `Boolean` | 참/거짓 |
| `Date` | 시간 없는 날짜 |
| `Datetime` | 시간으로 날짜 |
| `Time` | 날짜 없는 시간 |
| `Duration` | 시간 지속 |

### 메서드

#### `ColumnSchema.to_dict()`

```python
def to_dict(self) -> dict:
    """Convert to dictionary, excluding None values."""
```

#### `ColumnSchema.from_dict()`

```python
@classmethod
def from_dict(cls, data: dict) -> ColumnSchema:
    """Create ColumnSchema from dictionary."""
```

---

## YAML 형식

### 기본 스키마

```yaml
version: "1.0"
row_count: 10000
columns:
  id:
    name: id
    dtype: Int64
    nullable: false
    unique: true

  email:
    name: email
    dtype: String
    nullable: true
    pattern: "^[\\w.+-]+@[\\w-]+\\.[\\w.-]+$"

  age:
    name: age
    dtype: Int64
    nullable: true
    min_value: 0
    max_value: 150

  status:
    name: status
    dtype: String
    nullable: false
    allowed_values:
      - active
      - inactive
      - pending

  created_at:
    name: created_at
    dtype: Date
    nullable: false
```

### 학습된 스키마(Learned Schema)

```yaml
version: "1.0"
row_count: 50000
columns:
  user_id:
    name: user_id
    dtype: Int64
    nullable: false
    unique: true
    min_value: 1
    max_value: 50000
    null_ratio: 0.0
    unique_ratio: 1.0

  age:
    name: age
    dtype: Int64
    nullable: true
    min_value: 18
    max_value: 85
    null_ratio: 0.02
    unique_ratio: 0.068
    mean: 34.5
    std: 12.3
    quantiles:
      "25%": 25.0
      "50%": 33.0
      "75%": 42.0

  country:
    name: country
    dtype: String
    nullable: false
    allowed_values:
      - US
      - UK
      - CA
      - AU
    null_ratio: 0.0
    unique_ratio: 0.00008
```

---

## 사용 예시

### 학습 및 저장 스키마

```python
import truthound as th

# Learn schema from reference data
schema = th.learn("reference_data.csv")

# Inspect learned schema
print(f"Columns: {schema.get_column_names()}")
print(f"Row count: {schema.row_count}")

for col_name, col_schema in schema.columns.items():
    print(f"\n{col_name}:")
    print(f"  Type: {col_schema.dtype}")
    print(f"  Nullable: {col_schema.nullable}")
    if col_schema.min_value is not None:
        print(f"  Range: [{col_schema.min_value}, {col_schema.max_value}]")
    if col_schema.allowed_values:
        print(f"  Allowed: {col_schema.allowed_values}")

# Save to file
schema.save("schema.yaml")
```

### 데이터베이스에서 스키마 배우기

```python
import truthound as th
from truthound.datasources.sql import SQLiteDataSource, PostgreSQLDataSource

# Learn schema from SQLite database
source = SQLiteDataSource(database="mydb.db", table="users")
schema = th.learn(source=source)
schema.save("users_schema.yaml")

# Learn schema from PostgreSQL
source = PostgreSQLDataSource(
    table="orders",
    host="localhost",
    database="mydb",
    user="postgres",
)
schema = th.learn(source=source)
print(f"Learned schema with {len(schema.columns)} columns")
```

### Schema로 검증하기

```python
import truthound as th

# Load schema
schema = Schema.load("schema.yaml")

# Validate new data against schema
report = th.check("new_data.csv", schema=schema)

if report.issues:
    print(f"Found {len(report.issues)} issues:")
    for issue in report.issues:
        print(f"  [{issue.severity.value}] {issue.column}: {issue.issue_type}")
```

### 프로그램 스키마 생성

```python
from truthound.schema import Schema, ColumnSchema

schema = Schema(
    version="1.0",
    row_count=None,  # Unknown
    columns={
        "order_id": ColumnSchema(
            name="order_id",
            dtype="Int64",
            nullable=False,
            unique=True,
        ),
        "customer_email": ColumnSchema(
            name="customer_email",
            dtype="String",
            nullable=False,
            pattern=r"^[\w.+-]+@[\w-]+\.[\w.-]+$",
        ),
        "total": ColumnSchema(
            name="total",
            dtype="Float64",
            nullable=False,
            min_value=0.0,
        ),
        "status": ColumnSchema(
            name="status",
            dtype="String",
            nullable=False,
            allowed_values=["pending", "shipped", "delivered", "cancelled"],
        ),
    },
)

schema.save("orders_schema.yaml")
```

### 제한없는 스키마(Schema with Constraints Only)

```python
import truthound as th

# Learn schema without statistics
schema = th.learn("data.csv", infer_constraints=False)

# This gives you just types and basic properties
for col_name, col_schema in schema.columns.items():
    print(f"{col_name}: {col_schema.dtype}")
```

## 관련 문서

- [th.learn()](core-functions.md#thlearn) - 데이터에서 스키마 알아보기
- [th.check()](core-functions.md#thcheck) - 스키마로 검증
- [CLI: 배우기](../cli/core/learn.md) - CLI 동급
