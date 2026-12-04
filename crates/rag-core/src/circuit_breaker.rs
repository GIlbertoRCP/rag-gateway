use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    Closed,
    Open,
    HalfOpen,
}

impl CircuitState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::Open => "open",
            Self::HalfOpen => "half_open",
        }
    }
}

struct Inner {
    state: CircuitState,
    consecutive_failures: u32,
    opened_at: Option<Instant>,
    half_open_probe_in_flight: bool,
}

/// Thread-safe circuit breaker (`Closed` -> `Open` -> `HalfOpen`) protecting the gateway's
/// critical path from Redis stalls or outages via fast fail-open graceful degradation.
pub struct CircuitBreaker {
    failure_threshold: u32,
    cooldown: Duration,
    inner: Mutex<Inner>,
}

impl CircuitBreaker {
    pub fn new(failure_threshold: u32, cooldown: Duration) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            cooldown,
            inner: Mutex::new(Inner {
                state: CircuitState::Closed,
                consecutive_failures: 0,
                opened_at: None,
                half_open_probe_in_flight: false,
            }),
        }
    }

    /// Returns `true` if the caller should attempt the downstream call, or `false` if the
    /// circuit is open and the caller should immediately degrade gracefully.
    pub fn allow_request(&self) -> bool {
        let mut g = self.inner.lock().expect("circuit breaker lock poisoned");
        match g.state {
            CircuitState::Closed => true,
            CircuitState::Open => {
                if g.opened_at
                    .is_some_and(|opened| opened.elapsed() >= self.cooldown)
                {
                    g.state = CircuitState::HalfOpen;
                    g.half_open_probe_in_flight = true;
                    true
                } else {
                    false
                }
            }
            CircuitState::HalfOpen => {
                if !g.half_open_probe_in_flight {
                    g.half_open_probe_in_flight = true;
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn record_success(&self) {
        let mut g = self.inner.lock().expect("circuit breaker lock poisoned");
        g.state = CircuitState::Closed;
        g.consecutive_failures = 0;
        g.opened_at = None;
        g.half_open_probe_in_flight = false;
    }

    pub fn record_failure(&self) {
        let mut g = self.inner.lock().expect("circuit breaker lock poisoned");
        match g.state {
            CircuitState::Closed => {
                g.consecutive_failures += 1;
                if g.consecutive_failures >= self.failure_threshold {
                    g.state = CircuitState::Open;
                    g.opened_at = Some(Instant::now());
                }
            }
            CircuitState::HalfOpen => {
                g.state = CircuitState::Open;
                g.opened_at = Some(Instant::now());
                g.half_open_probe_in_flight = false;
            }
            CircuitState::Open => {
                g.opened_at = Some(Instant::now());
            }
        }
    }

    pub fn state(&self) -> CircuitState {
        let g = self.inner.lock().expect("circuit breaker lock poisoned");
        g.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn test_circuit_breaker_open_half_open_and_recovery() {
        let cb = CircuitBreaker::new(2, Duration::from_millis(40));
        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.allow_request());

        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.allow_request());

        // After cooldown, one probe is allowed in HalfOpen
        thread::sleep(Duration::from_millis(50));
        assert!(cb.allow_request());
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        // Concurrent second request while probe is in-flight is rejected
        assert!(!cb.allow_request());

        // Probe fails -> immediately re-opens
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        // Next cooldown -> probe succeeds -> closes cleanly
        thread::sleep(Duration::from_millis(50));
        assert!(cb.allow_request());
        cb.record_success();
        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.allow_request());
    }
}
