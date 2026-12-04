use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone)]
struct Bucket {
    tokens: f64,
    last_refill: Instant,
}

/// Per-client thread-safe token-bucket rate limiter.
#[derive(Debug)]
pub struct TokenBucketLimiter {
    capacity: f64,
    refill_per_sec: f64,
    buckets: Mutex<HashMap<String, Bucket>>,
}

impl TokenBucketLimiter {
    pub fn new(capacity: f64, refill_per_sec: f64) -> Self {
        Self {
            capacity: capacity.max(1.0),
            refill_per_sec: refill_per_sec.max(0.1),
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Attempts to consume 1 token for `client_id`. Returns `true` if allowed.
    pub fn allow(&self, client_id: &str) -> bool {
        let now = Instant::now();
        let mut guard = self.buckets.lock().expect("rate limiter mutex poisoned");
        let bucket = guard
            .entry(client_id.to_string())
            .or_insert_with(|| Bucket {
                tokens: self.capacity,
                last_refill: now,
            });

        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        bucket.tokens = (bucket.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        bucket.last_refill = now;

        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn test_token_bucket_exhaustion_and_refill() {
        let limiter = TokenBucketLimiter::new(2.0, 20.0);
        assert!(limiter.allow("client-a"));
        assert!(limiter.allow("client-a"));
        assert!(!limiter.allow("client-a"));
        // Separate client has independent bucket
        assert!(limiter.allow("client-b"));

        thread::sleep(Duration::from_millis(65));
        assert!(limiter.allow("client-a"));
    }
}
