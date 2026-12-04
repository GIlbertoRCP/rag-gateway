use std::sync::{Arc, Mutex};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Bounded, async-aware RAII session pool for parallel CPU-bound ML inference.
/// Replaces a single global Mutex with `N` independent model sessions guarded by a Tokio Semaphore,
/// eliminating head-of-line blocking under concurrent gRPC load.
pub struct SessionPool<T> {
    slots: Arc<Mutex<Vec<T>>>,
    semaphore: Arc<Semaphore>,
    size: usize,
}

pub struct PooledSession<T> {
    item: Option<T>,
    slots: Arc<Mutex<Vec<T>>>,
    _permit: OwnedSemaphorePermit,
}

impl<T> PooledSession<T> {
    pub fn get(&self) -> &T {
        self.item.as_ref().expect("pooled session missing")
    }
}

impl<T> Drop for PooledSession<T> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take() {
            let mut guard = self.slots.lock().expect("session pool lock poisoned");
            guard.push(item);
        }
    }
}

impl<T> SessionPool<T> {
    pub fn new(items: Vec<T>) -> Self {
        let size = items.len().max(1);
        Self {
            slots: Arc::new(Mutex::new(items)),
            semaphore: Arc::new(Semaphore::new(size)),
            size,
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub async fn acquire(&self) -> PooledSession<T> {
        let permit = Arc::clone(&self.semaphore)
            .acquire_owned()
            .await
            .expect("session pool semaphore closed");
        let item = {
            let mut guard = self.slots.lock().expect("session pool lock poisoned");
            guard.pop().expect("session pool empty despite permit")
        };
        PooledSession {
            item: Some(item),
            slots: Arc::clone(&self.slots),
            _permit: permit,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[tokio::test]
    async fn test_session_pool_runs_parallel_and_returns_slots() {
        let pool = Arc::new(SessionPool::new(vec![1usize, 2, 3, 4]));
        assert_eq!(pool.size(), 4);

        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..12 {
            let pool = Arc::clone(&pool);
            let active = Arc::clone(&active);
            let max_active = Arc::clone(&max_active);
            handles.push(tokio::spawn(async move {
                let session = pool.acquire().await;
                let _id = *session.get();
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                max_active.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(20)).await;
                active.fetch_sub(1, Ordering::SeqCst);
            }));
        }

        for h in handles {
            h.await.unwrap();
        }

        let peak = max_active.load(Ordering::SeqCst);
        assert!(peak >= 2, "expected parallel execution, peak={peak}");
        assert!(peak <= 4, "exceeded pool capacity, peak={peak}");

        // All 4 slots must be returned cleanly.
        let s1 = pool.acquire().await;
        let s2 = pool.acquire().await;
        let s3 = pool.acquire().await;
        let s4 = pool.acquire().await;
        drop((s1, s2, s3, s4));
    }
}
