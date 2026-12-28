//! Error scopes and waiting, shared by every operation that touches the device.

use super::signal::Receiver;
use super::{invalid, io_error};
use orbital_core_base::os::OsError;

/// wgpu 26 error scopes belong to the device, and every program shares the one slot device: without this, one
/// program's scope pops another's error. Waiters take it in the order they asked and wait without holding a thread, so
/// a second `gpu/*` ask polled while the first holds it queues instead of blocking.
static SCOPE: Gate = Gate::new();

struct GateState {
    held: bool,
    next: u64,
    queue: std::collections::VecDeque<(u64, std::task::Waker)>,
}

struct Gate {
    state: std::sync::Mutex<GateState>,
}

impl Gate {
    const fn new() -> Self {
        Self { state: std::sync::Mutex::new(GateState { held: false, next: 0, queue: std::collections::VecDeque::new() }) }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn enter(&self) -> Enter<'_> {
        Enter { gate: self, ticket: None }
    }

    /// Run `f` alone. A pop closes its scope as it is called and answers later, so what `f` answers is awaited after the
    /// gate is given back and the next asker does not wait for it.
    async fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let _held = self.enter().await;
        f()
    }
}

struct Enter<'a> {
    gate: &'a Gate,
    ticket: Option<u64>,
}

struct Held<'a>(&'a Gate);

impl<'a> std::future::Future for Enter<'a> {
    type Output = Held<'a>;

    fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Held<'a>> {
        let gate = self.gate;
        let mut state = gate.state();
        match self.ticket {
            None if !state.held && state.queue.is_empty() => {
                state.held = true;
                std::task::Poll::Ready(Held(gate))
            }
            None => {
                let ticket = state.next;
                state.next += 1;
                state.queue.push_back((ticket, cx.waker().clone()));
                drop(state);
                self.ticket = Some(ticket);
                std::task::Poll::Pending
            }
            Some(ticket) => {
                if !state.held && state.queue.front().is_some_and(|(first, _)| *first == ticket) {
                    state.queue.pop_front();
                    state.held = true;
                    drop(state);
                    self.ticket = None;
                    return std::task::Poll::Ready(Held(gate));
                }
                if let Some(entry) = state.queue.iter_mut().find(|(queued, _)| *queued == ticket) {
                    entry.1 = cx.waker().clone();
                }
                std::task::Poll::Pending
            }
        }
    }
}

impl Drop for Enter<'_> {
    fn drop(&mut self) {
        let Some(ticket) = self.ticket else { return };
        let mut state = self.gate.state();
        let was_first = state.queue.front().is_some_and(|(first, _)| *first == ticket);
        state.queue.retain(|(queued, _)| *queued != ticket);
        if was_first && !state.held {
            if let Some((_, waker)) = state.queue.front() {
                waker.wake_by_ref();
            }
        }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.held = false;
        if let Some((_, waker)) = state.queue.front() {
            waker.wake_by_ref();
        }
    }
}

/// Run `f` with validation and out-of-memory scopes open: a wgpu error becomes the answer instead of the
/// device's panicking uncaptured-error handler.
pub(super) async fn scoped<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T, OsError> {
    let (checked, out) = scoped_beside(device, f).await;
    checked.map(|()| out)
}

/// [`scoped`], giving `f`'s value even when the scopes caught an error, for work `f` began that must be ended.
pub(super) async fn scoped_beside<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (Result<(), OsError>, T) {
    let (out, validation, memory) = SCOPE
        .hold(|| {
            device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            (f(), device.pop_error_scope(), device.pop_error_scope())
        })
        .await;
    let (validation, memory) = (validation.await, memory.await);
    let checked = match (validation, memory) {
        (Some(error), _) => Err(invalid(error.to_string())),
        (None, Some(error)) => Err(io_error(error.to_string())),
        (None, None) => Ok(()),
    };
    (checked, out)
}

/// Let the device run its callbacks until `done` settles. The browser event loop does that by itself.
pub(super) fn drive<T>(device: &wgpu::Device, done: &Receiver<T>) -> Result<(), OsError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        poll_until(device, || done.settled())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (device, done);
        Ok(())
    }
}

/// Run the device's callbacks until `done`, holding none of the device's locks between polls, so other work is still
/// submitted meanwhile.
///
/// A blocking `poll(wait)` notices finished work about 1.5 ms late on Metal, so this polls without blocking and sleeps
/// between polls, from 20 µs doubling to 500 µs: short work is seen within tens of microseconds, long work costs a few
/// polls per millisecond.
#[cfg(not(target_arch = "wasm32"))]
pub fn poll_until(device: &wgpu::Device, done: impl Fn() -> bool) -> Result<(), OsError> {
    let mut pause = std::time::Duration::from_micros(20);
    loop {
        device
            .poll(wgpu::PollType::Poll)
            .map_err(|e| io_error(format!("device poll failed: {e}")))?;
        if done() {
            return Ok(());
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(std::time::Duration::from_micros(500));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake};

    struct Woken(AtomicUsize);

    impl Wake for Woken {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn poll_once<F: Future + Unpin>(future: &mut F, woken: &Arc<Woken>) -> Poll<F::Output> {
        let waker = std::task::Waker::from(Arc::clone(woken));
        Pin::new(future).poll(&mut Context::from_waker(&waker))
    }

    use std::pin::Pin;

    #[test]
    fn a_second_asker_waits_without_blocking_and_runs_in_the_order_it_asked() {
        let gate = Gate::new();
        let (first_woken, second_woken, third_woken) = (Arc::new(Woken(AtomicUsize::new(0))), Arc::new(Woken(AtomicUsize::new(0))), Arc::new(Woken(AtomicUsize::new(0))));
        let mut first = gate.enter();
        let held = match poll_once(&mut first, &first_woken) {
            Poll::Ready(held) => held,
            Poll::Pending => panic!("an idle gate is taken at once"),
        };
        let mut second = gate.enter();
        let mut third = gate.enter();
        assert!(poll_once(&mut second, &second_woken).is_pending(), "the second asker queues while the first holds");
        assert!(poll_once(&mut third, &third_woken).is_pending(), "the third asker queues behind the second");
        drop(held);
        assert_eq!(second_woken.0.load(Ordering::SeqCst), 1, "the release wakes the first in line");
        assert_eq!(third_woken.0.load(Ordering::SeqCst), 0, "control: the next in line is not woken");
        assert!(poll_once(&mut third, &third_woken).is_pending(), "control: the third does not pass the second");
        let second_held = match poll_once(&mut second, &second_woken) {
            Poll::Ready(held) => held,
            Poll::Pending => panic!("the second runs once the first ends"),
        };
        drop(second_held);
        assert_eq!(third_woken.0.load(Ordering::SeqCst), 1);
        assert!(poll_once(&mut third, &third_woken).is_ready());
    }

    #[test]
    fn an_answer_still_on_its_way_keeps_nobody_waiting() {
        let gate = Gate::new();
        let woken = Arc::new(Woken(AtomicUsize::new(0)));
        let (answer, on_its_way) = super::super::signal::signal::<u32>();
        let mut first = Box::pin(async { gate.hold(|| on_its_way).await.await });
        assert!(poll_once(&mut first, &woken).is_pending(), "the first asker waits for its answer");
        let mut second = Box::pin(gate.hold(|| 2));
        assert!(matches!(poll_once(&mut second, &woken), Poll::Ready(2)), "the second runs meanwhile");
        answer.send(1);
        assert!(matches!(poll_once(&mut first, &woken), Poll::Ready(Ok(1))), "control: the first still gets its own answer");
    }

    #[test]
    fn an_asker_that_gives_up_hands_its_place_on() {
        let gate = Gate::new();
        let (woken_a, woken_b) = (Arc::new(Woken(AtomicUsize::new(0))), Arc::new(Woken(AtomicUsize::new(0))));
        let mut holder = gate.enter();
        let held = match poll_once(&mut holder, &woken_a) {
            Poll::Ready(held) => held,
            Poll::Pending => panic!("an idle gate is taken at once"),
        };
        let mut gives_up = gate.enter();
        let mut waits = gate.enter();
        assert!(poll_once(&mut gives_up, &woken_a).is_pending());
        assert!(poll_once(&mut waits, &woken_b).is_pending());
        drop(held);
        drop(gives_up);
        assert!(woken_b.0.load(Ordering::SeqCst) >= 1, "the one behind is woken when the one in front leaves");
        assert!(poll_once(&mut waits, &woken_b).is_ready());
    }
}
