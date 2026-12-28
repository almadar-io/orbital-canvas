//! How many pictures a page or a window may have under way on the graphics card.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

/// One picture at a time: the next is drawn when the card has finished the last. A page that sends pictures faster
/// than the card draws them only makes a queue, and everything else sent to the card (a scene's own compute work)
/// waits behind it.
pub struct PicturesUnderWay {
    /// How many may be under way together.
    most: u64,
    sent: u64,
    card: Arc<Card>,
    owed: bool,
    /// Whether the page already waits for the picture under way.
    waited: bool,
}

/// What the graphics card reports back.
#[derive(Default)]
struct Card {
    done: AtomicU64,
    waiting: Mutex<Option<Waker>>,
}

/// Resolves when the card has finished enough pictures for a held-back one to be sent.
pub struct CardFree {
    card: Arc<Card>,
    sent: u64,
}

impl CardFree {
    /// Whether the card has finished them now.
    pub fn is_free(&self) -> bool {
        self.card.done.load(Ordering::Acquire) >= self.sent
    }
}

impl Future for CardFree {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        *self.card.waiting.lock().unwrap_or_else(PoisonError::into_inner) = Some(cx.waker().clone());
        if self.is_free() {
            return Poll::Ready(());
        }
        Poll::Pending
    }
}

impl Default for PicturesUnderWay {
    fn default() -> Self {
        Self::at_most(1)
    }
}

impl PicturesUnderWay {
    /// At most `most` pictures together: with two, the card draws one while the next is prepared.
    pub fn at_most(most: u64) -> Self {
        Self { most: most.max(1), sent: 0, card: Arc::default(), owed: false, waited: false }
    }

    /// Whether a picture may be sent now; if not, it is owed until one was sent.
    pub fn may_send(&mut self) -> bool {
        self.owed = self.sent >= self.card.done.load(Ordering::Acquire) + self.most;
        !self.owed
    }

    /// Counts a picture as sent. The answer is to be called when the card has finished it.
    pub fn sent(&mut self) -> impl FnOnce() + Send + 'static {
        self.sent += 1;
        self.owed = false;
        self.waited = false;
        let card = self.card.clone();
        move || {
            card.done.fetch_add(1, Ordering::Release);
            let waiting = card.waiting.lock().unwrap_or_else(PoisonError::into_inner).take();
            if let Some(waker) = waiting {
                waker.wake();
            }
        }
    }

    /// The moment a held-back picture may be sent, so that the page need not wait for its next frame with the card
    /// idle. Answered once for each picture under way.
    pub fn card_free(&mut self) -> Option<CardFree> {
        if !self.owed || self.waited {
            return None;
        }
        self.waited = true;
        Some(CardFree { card: self.card.clone(), sent: (self.sent + 1).saturating_sub(self.most) })
    }

    /// Whether a picture was held back and none has been sent since.
    pub fn owed(&self) -> bool {
        self.owed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::task::Wake;

    #[derive(Default)]
    struct Woken(AtomicUsize);

    impl Wake for Woken {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn a_picture_waits_until_the_card_has_finished_the_last_one() {
        let mut pictures = PicturesUnderWay::default();
        assert!(pictures.may_send());
        let finished = pictures.sent();
        assert!(!pictures.may_send());
        assert!(pictures.owed());
        finished();
        assert!(pictures.owed(), "it is still owed until it is sent");
        assert!(pictures.may_send());
        let _finished = pictures.sent();
        assert!(!pictures.owed());
    }

    #[test]
    fn a_held_back_picture_hears_once_when_the_card_is_free() {
        let mut pictures = PicturesUnderWay::default();
        let finished = pictures.sent();
        assert!(pictures.card_free().is_none(), "nothing is held back yet");
        assert!(!pictures.may_send());
        let mut free = Box::pin(pictures.card_free().expect("one is held back"));
        assert!(pictures.card_free().is_none(), "asked once for each picture under way");
        let woken = Arc::new(Woken::default());
        let waker = Waker::from(woken.clone());
        assert!(free.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
        finished();
        assert_eq!(woken.0.load(Ordering::Relaxed), 1);
        assert!(free.as_mut().poll(&mut Context::from_waker(&waker)).is_ready());
        let _finished = pictures.sent();
        assert!(!pictures.may_send());
        assert!(pictures.card_free().is_some(), "the next picture under way is waited for anew");
    }

    #[test]
    fn with_two_under_way_the_third_waits_for_the_first() {
        let mut pictures = PicturesUnderWay::at_most(2);
        let first = pictures.sent();
        assert!(pictures.may_send());
        let _second = pictures.sent();
        assert!(!pictures.may_send());
        let free = pictures.card_free().expect("one is held back");
        assert!(!free.is_free());
        first();
        assert!(free.is_free());
        assert!(pictures.may_send());
    }

    #[test]
    fn a_picture_sent_out_of_turn_is_waited_for_too() {
        let mut pictures = PicturesUnderWay::default();
        let first = pictures.sent();
        let second = pictures.sent();
        first();
        assert!(!pictures.may_send());
        second();
        assert!(pictures.may_send());
    }
}
