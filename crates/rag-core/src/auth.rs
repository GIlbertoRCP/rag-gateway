use crate::types::{normalize_tenant_id, DEFAULT_TENANT_ID};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Principal {
    /// Open development mode (no `API_KEYS` configured).
    Anonymous,
    /// Authenticated key bound strictly to a single tenant namespace.
    Tenant {
        tenant_id: String,
        key_label: String,
    },
    /// Administrative wildcard key (`key:*`) permitted to act on any tenant.
    Admin { key_label: String },
}

impl Principal {
    /// Resolves and authorizes the effective `tenant_id` for a request.
    /// Rejects cross-tenant spoofing attempts with `Err(...)`.
    pub fn authorize_tenant(&self, requested_raw: &str) -> Result<String, AuthError> {
        let trimmed = requested_raw.trim();
        match self {
            Self::Anonymous | Self::Admin { .. } => {
                normalize_tenant_id(trimmed).map_err(AuthError::InvalidTenant)
            }
            Self::Tenant { tenant_id, .. } => {
                if trimmed.is_empty() {
                    return Ok(tenant_id.clone());
                }
                let normalized = normalize_tenant_id(trimmed).map_err(AuthError::InvalidTenant)?;
                if normalized != *tenant_id {
                    return Err(AuthError::PermissionDenied(format!(
                        "API key is bound to tenant '{tenant_id}' and cannot access tenant '{normalized}'"
                    )));
                }
                Ok(tenant_id.clone())
            }
        }
    }

    /// Safe non-secret identifier suitable for structured logs and rate-limit buckets.
    pub fn audit_identity(&self) -> Option<&str> {
        match self {
            Self::Anonymous => None,
            Self::Tenant { key_label, .. } | Self::Admin { key_label } => Some(key_label.as_str()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    Unauthenticated(String),
    PermissionDenied(String),
    InvalidTenant(String),
}

#[derive(Debug, Clone)]
struct ApiKeyEntry {
    secret: Vec<u8>,
    binding: KeyBinding,
    label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum KeyBinding {
    Tenant(String),
    Admin,
}

/// Constant-time API key + tenant-binding policy.
/// When configured with empty `API_KEYS`, operates in open dev mode.
#[derive(Debug, Clone)]
pub struct AuthPolicy {
    entries: Vec<ApiKeyEntry>,
}

impl AuthPolicy {
    /// Parses comma-separated `secret:tenant` pairs (use `secret:*` for admin wildcard keys).
    pub fn from_spec(spec: &str) -> Result<Self, String> {
        let mut entries = Vec::new();
        for (idx, raw_pair) in spec.split(',').enumerate() {
            let pair = raw_pair.trim();
            if pair.is_empty() {
                continue;
            }
            let Some((secret, scope)) = pair.rsplit_once(':') else {
                return Err(format!(
                    "invalid API_KEYS entry #{}: expected '<secret>:<tenant_id|*>'",
                    idx + 1
                ));
            };
            let secret = secret.trim();
            let scope = scope.trim();
            if secret.len() < 6 {
                return Err(format!(
                    "invalid API_KEYS entry #{}: secret must be at least 6 characters",
                    idx + 1
                ));
            }
            let (binding, label) = if scope == "*" {
                (KeyBinding::Admin, format!("admin-key-{}", idx + 1))
            } else {
                let tenant = normalize_tenant_id(scope)?;
                (KeyBinding::Tenant(tenant.clone()), format!("key-{tenant}"))
            };
            entries.push(ApiKeyEntry {
                secret: secret.as_bytes().to_vec(),
                binding,
                label,
            });
        }
        Ok(Self { entries })
    }

    pub fn is_enabled(&self) -> bool {
        !self.entries.is_empty()
    }

    pub fn key_count(&self) -> usize {
        self.entries.len()
    }

    /// Authenticates an optional API key using constant-time scanning across all configured keys.
    pub fn authenticate(&self, presented_key: Option<&str>) -> Result<Principal, AuthError> {
        if !self.is_enabled() {
            return Ok(Principal::Anonymous);
        }
        let Some(raw) = presented_key.map(str::trim).filter(|s| !s.is_empty()) else {
            return Err(AuthError::Unauthenticated(
                "missing API key (supply x-api-key or Authorization: Bearer <key>)".to_string(),
            ));
        };
        let presented = raw.as_bytes();

        // Scan every configured key in constant time without short-circuiting on first match.
        let mut matched: Option<&ApiKeyEntry> = None;
        for entry in &self.entries {
            if ct_eq(presented, &entry.secret) {
                matched = Some(entry);
            }
        }

        match matched {
            Some(entry) => match &entry.binding {
                KeyBinding::Admin => Ok(Principal::Admin {
                    key_label: entry.label.clone(),
                }),
                KeyBinding::Tenant(tenant_id) => Ok(Principal::Tenant {
                    tenant_id: tenant_id.clone(),
                    key_label: entry.label.clone(),
                }),
            },
            None => Err(AuthError::Unauthenticated("invalid API key".to_string())),
        }
    }
}

/// Constant-time byte slice equality (no early exit on mismatching bytes).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: u8 = if a.len() == b.len() { 0 } else { 1 };
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0
}

/// Helper for default tenant fallback in tests/callers.
pub fn default_tenant() -> &'static str {
    DEFAULT_TENANT_ID
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disabled_policy_allows_anonymous_and_normalizes_tenant() {
        let policy = AuthPolicy::from_spec("").unwrap();
        assert!(!policy.is_enabled());
        let p = policy.authenticate(None).unwrap();
        assert_eq!(p, Principal::Anonymous);
        assert_eq!(p.authorize_tenant("").unwrap(), "default");
        assert_eq!(p.authorize_tenant("Acme-Corp").unwrap(), "acme-corp");
    }

    #[test]
    fn test_tenant_key_binding_and_anti_spoofing() {
        let policy = AuthPolicy::from_spec(
            "sk-acme-secret:acme-corp,sk-globex-secret:globex-inc,sk-admin-root:*",
        )
        .unwrap();
        assert!(policy.is_enabled());
        assert_eq!(policy.key_count(), 3);

        // Missing or wrong key -> Unauthenticated
        assert!(matches!(
            policy.authenticate(None),
            Err(AuthError::Unauthenticated(_))
        ));
        assert!(matches!(
            policy.authenticate(Some("sk-wrong-key")),
            Err(AuthError::Unauthenticated(_))
        ));

        // Valid tenant key binds automatically when tenant_id is omitted
        let acme = policy.authenticate(Some("sk-acme-secret")).unwrap();
        assert_eq!(acme.authorize_tenant("").unwrap(), "acme-corp");
        assert_eq!(acme.authorize_tenant("acme-corp").unwrap(), "acme-corp");

        // Spoofing another tenant -> PermissionDenied
        assert!(matches!(
            acme.authorize_tenant("globex-inc"),
            Err(AuthError::PermissionDenied(_))
        ));
        assert!(matches!(
            acme.authorize_tenant("default"),
            Err(AuthError::PermissionDenied(_))
        ));

        // Admin wildcard key can access any tenant
        let admin = policy.authenticate(Some("sk-admin-root")).unwrap();
        assert_eq!(admin.authorize_tenant("").unwrap(), "default");
        assert_eq!(admin.authorize_tenant("globex-inc").unwrap(), "globex-inc");
    }

    #[test]
    fn test_constant_time_equality() {
        assert!(ct_eq(b"secret-123", b"secret-123"));
        assert!(!ct_eq(b"secret-123", b"secret-124"));
        assert!(!ct_eq(b"secret-123", b"secret-1234"));
        assert!(!ct_eq(b"", b"a"));
    }
}
