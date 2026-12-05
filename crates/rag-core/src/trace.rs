use uuid::Uuid;

/// Lightweight W3C Trace Context (`traceparent`) helper with zero external dependencies.
/// Format: `00-<32-hex-trace-id>-<16-hex-span-id>-<2-hex-flags>`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceContext {
    pub trace_id: String,
    pub span_id: String,
    pub sampled: bool,
}

impl TraceContext {
    /// Generates a fresh W3C Trace Context using random UUIDv4 entropy.
    pub fn generate() -> Self {
        let trace_uuid = Uuid::new_v4();
        let span_uuid = Uuid::new_v4();
        let trace_id = trace_uuid.simple().to_string();
        let span_id = span_uuid.simple().to_string()[..16].to_string();
        Self {
            trace_id,
            span_id,
            sampled: true,
        }
    }

    /// Parses an incoming W3C `traceparent` header, minting a new child span ID while
    /// preserving the caller's `trace_id`. Falls back to a fresh context if malformed.
    pub fn from_traceparent_or_new(header: Option<&str>) -> Self {
        if let Some(raw) = header {
            if let Some(parsed) = Self::parse(raw) {
                let child_span = Uuid::new_v4().simple().to_string()[..16].to_string();
                return Self {
                    trace_id: parsed.trace_id,
                    span_id: child_span,
                    sampled: parsed.sampled,
                };
            }
        }
        Self::generate()
    }

    /// Strict W3C `traceparent` v00 parser.
    pub fn parse(raw: &str) -> Option<Self> {
        let parts: Vec<&str> = raw.trim().split('-').collect();
        if parts.len() != 4 {
            return None;
        }
        let (version, trace_id, span_id, flags) = (parts[0], parts[1], parts[2], parts[3]);
        if version != "00" || trace_id.len() != 32 || span_id.len() != 16 || flags.len() != 2 {
            return None;
        }
        if !is_hex(trace_id) || !is_hex(span_id) || !is_hex(flags) {
            return None;
        }
        // W3C spec forbids all-zero trace_id or span_id.
        if trace_id.bytes().all(|b| b == b'0') || span_id.bytes().all(|b| b == b'0') {
            return None;
        }
        let flag_byte = u8::from_str_radix(flags, 16).ok()?;
        Some(Self {
            trace_id: trace_id.to_ascii_lowercase(),
            span_id: span_id.to_ascii_lowercase(),
            sampled: (flag_byte & 0x01) != 0,
        })
    }

    /// Formats as a valid W3C `traceparent` header string.
    pub fn to_traceparent(&self) -> String {
        let flags = if self.sampled { "01" } else { "00" };
        format!("00-{}-{}-{flags}", self.trace_id, self.span_id)
    }
}

fn is_hex(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_valid_w3c_traceparent_and_mint_child_span() {
        let incoming = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let ctx = TraceContext::from_traceparent_or_new(Some(incoming));
        assert_eq!(ctx.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736");
        assert_ne!(ctx.span_id, "00f067aa0ba902b7");
        assert_eq!(ctx.span_id.len(), 16);
        assert!(ctx.sampled);
        assert!(ctx
            .to_traceparent()
            .starts_with("00-4bf92f3577b34da6a3ce929d0e0e4736-"));
    }

    #[test]
    fn test_rejects_malformed_or_all_zero_traceparent() {
        assert!(
            TraceContext::parse("00-00000000000000000000000000000000-00f067aa0ba902b7-01")
                .is_none()
        );
        assert!(
            TraceContext::parse("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01")
                .is_none()
        );
        assert!(TraceContext::parse("invalid-header").is_none());

        let fallback = TraceContext::from_traceparent_or_new(Some("not-valid"));
        assert_eq!(fallback.trace_id.len(), 32);
        assert_eq!(fallback.span_id.len(), 16);
    }
}
