# 암호화 설정

Truthound은 정지 암호화를 제공하며, 여러 키 관리 공급자를 지원합니다.

## 빠른 시작

```python
from truthound.infrastructure.encryption import (
    configure_encryption,
    get_encryptor,
)

# Configure with AWS KMS
configure_encryption(
    provider="aws_kms",
    key_id="alias/truthound-data-key",
    aws_region="us-east-1",
)

# Encrypt/decrypt data
encryptor = get_encryptor()
encrypted = encryptor.encrypt(b"sensitive data")
decrypted = encryptor.decrypt(encrypted)
```

## EnterpriseEncryptionConfig

```python
from truthound.infrastructure.encryption import EnterpriseEncryptionConfig

config = EnterpriseEncryptionConfig(
    enabled=True,
    provider="local",
    # Options: local, vault, aws_kms, gcp_kms, azure_keyvault

    key_id="",                       # Key identifier

    # HashiCorp Vault
    vault_url="",
    vault_token="",
    vault_mount_point="transit",

    # AWS KMS
    aws_region="",

    # GCP KMS
    gcp_project_id="",
    gcp_location="global",
    gcp_key_ring="truthound",

    # Azure Key Vault
    azure_vault_url="",

    # Local (development only)
    local_key_file=".truthound_keys",
    local_master_password="",        # or TRUTHOUND_MASTER_KEY env var

    # Field-level encryption policies
    field_policies={},
)
```

## 주요 공급자

### LocalKeyProvider

개발 및 테스트 전용.

```python
from truthound.infrastructure.encryption import LocalKeyProvider

provider = LocalKeyProvider(
    key_file=".truthound_keys",
    master_password="${TRUTHOUND_MASTER_KEY}",
)

configure_encryption(provider=provider)
```

### VaultKeyProvider

HashiCorp Vault 전송 엔진.

```python
from truthound.infrastructure.encryption import VaultKeyProvider

provider = VaultKeyProvider(
    url="https://vault.example.com",
    token="${VAULT_TOKEN}",
    mount_point="transit",
    cache_ttl=300.0,  # Key cache TTL in seconds
)

configure_encryption(provider=provider)
```

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `url` | `str` | 필수 | Vault 서버 URL |
| `token` | `str \| None` | `None` | Vault 토큰 (또는 `VAULT_TOKEN` env var) |
| `mount_point` | `str` | `"transit"` | 운송 엔진 마운트 포인트 |
| `cache_ttl` | `float` | `300.0` | 키 캐시 TTL 초 |

### AwsKmsProvider

AWS Key Management 서비스입니다.

```python
from truthound.infrastructure.encryption import AwsKmsProvider

provider = AwsKmsProvider(
    key_id="alias/truthound-data-key",
    region="us-east-1",
)

configure_encryption(provider=provider)
```

기본 AWS 자격 증명 체인 사용:
1. 환경 변수 (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
2. 공유 자격 증명 파일 (`~/.aws/credentials`)
3. IAM 역할 (EC2/ECS/램다)

### GcpKmsProvider

구글 클라우드 KMS.

```python
from truthound.infrastructure.encryption import GcpKmsProvider

provider = GcpKmsProvider(
    key_name="data-key",
    project_id="my-project",
    location="us-central1",
    key_ring="truthound-keyring",
)

configure_encryption(provider=provider)
```

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `key_name` | `str` | 필수 | KMS 키 이름 |
| `project_id` | `str \| None` | `None` | GCP 프로젝트 ID (또는 `GCP_PROJECT_ID` env var) |
| `location` | `str` | `"global"` | KMS 위치 |
| `key_ring` | `str` | `"truthound"` | 키 링 이름 |

응용 프로그램 기본 자격 증명을 사용합니다.

### AzureKeyVaultProvider

Azure 키 Vault.

```python
from truthound.infrastructure.encryption import AzureKeyVaultProvider

provider = AzureKeyVaultProvider(
    vault_url="https://my-vault.vault.azure.net",
    key_name="truthound-key",
)

configure_encryption(provider=provider)
```

DefaultAzureCredential 인증에 사용됩니다.

## At-Rest 암호화

```python
from truthound.infrastructure.encryption import (
    AtRestEncryption,
    configure_encryption,
    get_encryptor,
)

# Local encryption (development)
encryptor = AtRestEncryption(
    algorithm="AES-256-GCM",
    key_file="/secure/encryption.key",
)

configure_encryption(encryptor)

# Encrypt sensitive data
encrypted = get_encryptor().encrypt(b"sensitive data")
decrypted = get_encryptor().decrypt(encrypted)
```

### 클라우드 KMS

```python
from truthound.infrastructure.encryption import AtRestEncryption, AwsKmsProvider

provider = AwsKmsProvider(key_id="alias/my-key")
encryptor = AtRestEncryption(key_provider=provider)

configure_encryption(encryptor)
```

## 필드 레벨 암호화

데이터 레코드의 특정 필드를 암호화합니다.

```python
from truthound.infrastructure.encryption import (
    FieldLevelEncryption,
    FieldEncryptionPolicy,
    AwsKmsProvider,
)

provider = AwsKmsProvider("alias/my-key")

fle = FieldLevelEncryption(
    provider=provider,
    policies={
        "ssn": FieldEncryptionPolicy(
            format_preserving=True,  # Preserve format (XXX-XX-XXXX)
        ),
        "email": FieldEncryptionPolicy(
            algorithm="aes_gcm",
        ),
        "credit_card": FieldEncryptionPolicy(
            format_preserving=True,
            mask_pattern="****-****-****-{last4}",
        ),
    },
)

# Encrypt specific fields
encrypted_record = fle.encrypt_record({
    "name": "John Doe",
    "ssn": "123-45-6789",
    "email": "john@example.com",
})

# Decrypt fields
decrypted_record = fle.decrypt_record(encrypted_record)
```

### 필드 암호화 정책

```python
from truthound.infrastructure.encryption import FieldEncryptionPolicy

policy = FieldEncryptionPolicy(
    algorithm="aes_gcm",           # Encryption algorithm
    format_preserving=False,       # Preserve original format
    deterministic=False,           # Same input = same output
    mask_pattern=None,             # Masking pattern for display
)
```

| 옵션 | 설명 |
|--------|-------------|
| `algorithm` | `aes_gcm` (기본값), `aes_cbc` |
| `format_preserving` | 필드 형식 보존 (e.g., SSN 형식) |
| `deterministic` | 암호화된 필드에서 검색 활성화 |
| `mask_pattern` | 마스크 디스플레이 패턴 |

## 환경 변수

| 변수 | 설명 |
|----------|-------------|
| `TRUTHOUND_MASTER_KEY` | 로컬 키 공급자 암호 |
| `AWS_REGION` | KMS를 위한 AWS 리전 |
| `GCP_PROJECT_ID` | GCP 프로젝트 ID |
| `VAULT_TOKEN` | HashiCorp Vault 토큰 |
| `AZURE_TENANT_ID` | Azure 테넌트 ID |
| `AZURE_CLIENT_ID` | Azure 클라이언트 ID |
| `AZURE_CLIENT_SECRET` | Azure 클라이언트 비밀 |

## 권장 사항

### 1. 운영에 클라우드 KMS 사용

```python
# Development
configure_encryption(
    provider="local",
    local_master_password="${TRUTHOUND_MASTER_KEY}",
)

# Production
configure_encryption(
    provider="aws_kms",
    key_id="alias/truthound-prod-key",
)
```

### 2. 키를 정기적으로 회전

클라우드 KMS 공급업체는 자동 키 회전을 지원합니다.

- AWS KMS: 자동 회전 활성화(연간)
- GCP KMS: 회전 일정 설정
- Azure Key Vault: 회전 정책 설정

### 3. 환경마다 별도의 키 사용

```python
# Development
key_id = "alias/truthound-dev-key"

# Staging
key_id = "alias/truthound-staging-key"

# Production
key_id = "alias/truthound-prod-key"
```

### 4. PII에 대한 필드 레벨 암호화 사용

```python
fle = FieldLevelEncryption(
    provider=provider,
    policies={
        "ssn": FieldEncryptionPolicy(format_preserving=True),
        "email": FieldEncryptionPolicy(),
        "phone": FieldEncryptionPolicy(),
        "credit_card": FieldEncryptionPolicy(format_preserving=True),
        "address": FieldEncryptionPolicy(),
    },
)
```

### 5. 검색 가능한 필드에 대해 결정론적 암호화 사용

```python
# Enable searching on encrypted email
policies = {
    "email": FieldEncryptionPolicy(
        deterministic=True,  # Same email always encrypts to same value
    ),
}

# Now you can search:
# SELECT * FROM users WHERE encrypted_email = encrypt('user@example.com')
```

## 보안 고려 사항

1. **코드에 키를 저장하지 않음** 환경 변수 또는 비밀 관리자 사용
2. **환경마다 별도의 키 사용** - 개발, 준비, 운영
3. **감사 로깅 활성화** - 모든 암호화/복호화 작업을 추적
4. **키를 정기적으로 회전** - 클라우드 KMS 자동 회전 사용
5. **형식 보존 암호화를 신중하게 사용** - 표준 암호화보다 덜 안전
6. **필요한 경우를 제외하고 결정론적 암호화를 피하라** - 주파수 분석 공격 지원
