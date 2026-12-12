//! Monotonic clocks and deterministic, cancellable timer tickets.
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClockId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimerTicket(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepOutcome {
    Yield,
    Parked(TimerTicket),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClockError {
    NegativeStart,
    NegativeDelay,
    Overflow,
    InvalidClock,
}
impl std::fmt::Display for ClockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NegativeStart => "negative clock start",
            Self::NegativeDelay => "negative sleep duration",
            Self::Overflow => "integer overflow",
            Self::InvalidClock => "invalid clock handle",
        })
    }
}
impl std::error::Error for ClockError {}

#[derive(Clone, Debug)]
enum Clock {
    Live(Instant),
    Virtual(i64),
}
#[derive(Clone, Debug)]
struct Timer {
    clock: ClockId,
    deadline: i64,
    live_deadline: Option<Instant>,
    fiber: u32,
}
#[derive(Clone, Debug, Default)]
pub struct ClockTable {
    clocks: Vec<Clock>,
    timers: BTreeMap<TimerTicket, Timer>,
    next_ticket: u64,
}
impl ClockTable {
    fn insert_clock(&mut self, clock: Clock) -> ClockId {
        let id = ClockId(u32::try_from(self.clocks.len()).expect("clock IDs exhausted"));
        self.clocks.push(clock);
        id
    }
    pub fn create_live(&mut self) -> ClockId {
        self.insert_clock(Clock::Live(Instant::now()))
    }
    pub fn create_virtual(&mut self, start_ms: i64) -> Result<ClockId, ClockError> {
        if start_ms < 0 {
            return Err(ClockError::NegativeStart);
        }
        Ok(self.insert_clock(Clock::Virtual(start_ms)))
    }
    pub fn now_ms(&self, id: ClockId) -> Result<i64, ClockError> {
        match self
            .clocks
            .get(id.0 as usize)
            .ok_or(ClockError::InvalidClock)?
        {
            Clock::Live(origin) => {
                i64::try_from(origin.elapsed().as_millis()).map_err(|_| ClockError::Overflow)
            }
            Clock::Virtual(now) => Ok(*now),
        }
    }
    pub fn schedule_sleep(
        &mut self,
        id: ClockId,
        delay_ms: i64,
        fiber_id: u32,
    ) -> Result<SleepOutcome, ClockError> {
        if delay_ms < 0 {
            return Err(ClockError::NegativeDelay);
        }
        let deadline = self
            .now_ms(id)?
            .checked_add(delay_ms)
            .ok_or(ClockError::Overflow)?;
        if delay_ms == 0 {
            return Ok(SleepOutcome::Yield);
        }
        let live_deadline = match self.clocks[id.0 as usize] {
            Clock::Live(origin) => Some(
                origin
                    .checked_add(Duration::from_millis(deadline as u64))
                    .ok_or(ClockError::Overflow)?,
            ),
            Clock::Virtual(_) => None,
        };
        let next = self
            .next_ticket
            .checked_add(1)
            .ok_or(ClockError::Overflow)?;
        let ticket = TimerTicket(self.next_ticket);
        self.next_ticket = next;
        self.timers.insert(
            ticket,
            Timer {
                clock: id,
                deadline,
                live_deadline,
                fiber: fiber_id,
            },
        );
        Ok(SleepOutcome::Parked(ticket))
    }
    pub fn cancel_ticket(&mut self, ticket: TimerTicket) -> bool {
        self.timers.remove(&ticket).is_some()
    }
    pub fn has_pending_timers(&self) -> bool {
        !self.timers.is_empty()
    }
    pub fn poll_ready(&mut self) -> Vec<(TimerTicket, u32)> {
        let now = Instant::now();
        let ready: Vec<_> = self
            .timers
            .iter()
            .filter_map(|(&ticket, timer)| {
                let due = match self.clocks[timer.clock.0 as usize] {
                    Clock::Live(_) => timer.live_deadline.is_some_and(|deadline| now >= deadline),
                    Clock::Virtual(current) => current >= timer.deadline,
                };
                due.then_some((ticket, timer.fiber))
            })
            .collect();
        for (ticket, _) in &ready {
            self.timers.remove(ticket);
        }
        ready
    }
    /// Advance every virtual clock with pending timers by the same minimum
    /// remaining delay, even when their absolute clock origins differ.
    pub fn advance_idle_virtual(&mut self) -> Vec<(TimerTicket, u32)> {
        let mut active = BTreeSet::new();
        let mut delta = None::<i64>;
        for timer in self.timers.values() {
            if let Clock::Virtual(now) = self.clocks[timer.clock.0 as usize] {
                active.insert(timer.clock);
                let remaining = timer.deadline.saturating_sub(now);
                delta = Some(delta.map_or(remaining, |d| d.min(remaining)));
            }
        }
        if let Some(delta) = delta {
            for id in active {
                if let Clock::Virtual(now) = &mut self.clocks[id.0 as usize] {
                    // A clock may be nearer i64::MAX than another clock's
                    // minimum delay. Saturation is safe: all its deadlines
                    // are representable and therefore ready at that point.
                    *now = now.checked_add(delta).unwrap_or(i64::MAX);
                }
            }
        }
        self.poll_ready()
    }
    pub fn next_live_deadline(&self) -> Option<Instant> {
        self.timers
            .values()
            .filter_map(|timer| timer.live_deadline)
            .min()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_validation_and_cancellation() {
        let mut table = ClockTable::default();
        assert_eq!(table.create_virtual(-1), Err(ClockError::NegativeStart));
        let c = table.create_virtual(i64::MAX).unwrap();
        assert_eq!(table.now_ms(c), Ok(i64::MAX));
        assert_eq!(
            table.schedule_sleep(c, -1, 0),
            Err(ClockError::NegativeDelay)
        );
        assert_eq!(table.schedule_sleep(c, 0, 0), Ok(SleepOutcome::Yield));
        assert_eq!(table.schedule_sleep(c, 1, 0), Err(ClockError::Overflow));
        assert_eq!(table.now_ms(ClockId(99)), Err(ClockError::InvalidClock));
        let c = table.create_virtual(0).unwrap();
        let SleepOutcome::Parked(t) = table.schedule_sleep(c, 1, 7).unwrap() else {
            panic!()
        };
        assert!(table.cancel_ticket(t));
        assert!(!table.cancel_ticket(t));
        assert!(!table.has_pending_timers());
        assert!(table.advance_idle_virtual().is_empty());
    }
    #[test]
    fn independent_clocks_advance_by_minimum_remaining_delay() {
        let mut table = ClockTable::default();
        let a = table.create_virtual(0).unwrap();
        let b = table.create_virtual(100).unwrap();
        let SleepOutcome::Parked(first) = table.schedule_sleep(b, 5, 1).unwrap() else {
            panic!()
        };
        let SleepOutcome::Parked(second) = table.schedule_sleep(a, 5, 2).unwrap() else {
            panic!()
        };
        let SleepOutcome::Parked(third) = table.schedule_sleep(b, 10, 3).unwrap() else {
            panic!()
        };
        assert_eq!(table.advance_idle_virtual(), vec![(first, 1), (second, 2)]);
        assert_eq!(table.now_ms(a), Ok(5));
        assert_eq!(table.now_ms(b), Ok(105));
        assert_eq!(table.advance_idle_virtual(), vec![(third, 3)]);
        assert_eq!(table.now_ms(b), Ok(110));
    }
}
