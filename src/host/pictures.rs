//! How many pictures a page may have under way on the graphics card.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// One picture at a time: the next is drawn when the card has finished the last. A page that sends pictures faster
/// than the card draws them only makes a queue, and everything else sent to the card (a scene's own compute work)
/// waits behind it.
#[derive(Default)]
pub struct PicturesUnderWay {
    sent: u64,
    done: Arc<AtomicU64>,
    owed: bool,
}

impl PicturesUnderWay {
    /// Whether a picture may be sent now; if not, it is owed until one was sent.
    pub fn may_send(&mut self) -> bool {
        self.owed = self.sent > self.done.load(Ordering::Relaxed);
        !self.owed
    }

    /// Counts a picture as sent. The answer is to be called when the card has finished it.
    pub fn sent(&mut self) -> impl FnOnce() + Send + 'static {
        self.sent += 1;
        self.owed = false;
        let done = self.done.clone();
        move || {
            done.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether a picture was held back and none has been sent since.
    pub fn owed(&self) -> bool {
        self.owed
    }
}

#[cfg(test)]
mod tests {
    use super::PicturesUnderWay;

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
