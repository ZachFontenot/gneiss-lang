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
    clocks: BTreeMap<ClockId, Clock>,
    next_id: u32,
    timers: BTreeMap<TimerTicket, Timer>,
    live_queue: BTreeSet<(Instant, TimerTicket)>,
    virtual_by_clock: BTreeMap<ClockId, BTreeSet<(i64, TimerTicket)>>,
    next_ticket: u64,
}
impl ClockTable {
    pub(super) fn count(&self) -> usize {
        self.clocks.len()
    }
    pub(super) fn sweep_unreachable(&mut self, mut live: BTreeSet<ClockId>) {
        live.extend(self.timers.values().map(|timer| timer.clock));
        self.clocks.retain(|id, _| live.contains(id));
    }
    fn insert_clock(&mut self, clock: Clock) -> Result<ClockId, ClockError> {
        let id = ClockId(self.next_id);
        self.next_id = self.next_id.checked_add(1).ok_or(ClockError::Overflow)?;
        self.clocks.insert(id, clock);
        Ok(id)
    }
    pub fn create_live(&mut self) -> Result<ClockId, ClockError> {
        self.insert_clock(Clock::Live(Instant::now()))
    }
    pub fn create_virtual(&mut self, start_ms: i64) -> Result<ClockId, ClockError> {
        if start_ms < 0 {
            return Err(ClockError::NegativeStart);
        }
        self.insert_clock(Clock::Virtual(start_ms))
    }
    pub fn now_ms(&self, id: ClockId) -> Result<i64, ClockError> {
        match self.clocks.get(&id).ok_or(ClockError::InvalidClock)? {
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
        let live_deadline = match self.clocks[&id] {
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
        if let Some(at) = live_deadline {
            self.live_queue.insert((at, ticket));
        } else {
            self.virtual_by_clock
                .entry(id)
                .or_default()
                .insert((deadline, ticket));
        }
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
        let Some(timer) = self.timers.remove(&ticket) else {
            return false;
        };
        if let Some(at) = timer.live_deadline {
            self.live_queue.remove(&(at, ticket));
        } else {
            let queue = self.virtual_by_clock.get_mut(&timer.clock).unwrap();
            queue.remove(&(timer.deadline, ticket));
            if queue.is_empty() {
                self.virtual_by_clock.remove(&timer.clock);
            }
        }
        true
    }
    pub fn has_pending_timers(&self) -> bool {
        !self.timers.is_empty()
    }
    pub fn poll_ready(&mut self) -> Vec<(TimerTicket, u32)> {
        // Virtual time changes only in advance_idle_virtual, which drains
        // due tickets immediately. Runnable turns need no virtual scan.
        let mut ready = Vec::new();
        self.drain_live(&mut ready);
        ready.sort_unstable_by_key(|entry| entry.0);
        ready
    }
    fn drain_live(&mut self, ready: &mut Vec<(TimerTicket, u32)>) {
        let now = Instant::now();
        while let Some(&(at, ticket)) = self.live_queue.first() {
            if at > now {
                break;
            }
            self.live_queue.pop_first();
            ready.push((ticket, self.timers.remove(&ticket).unwrap().fiber));
        }
    }
    pub(super) fn virtual_delay_ms(&self) -> Option<i64> {
        self.virtual_by_clock
            .iter()
            .map(|(id, queue)| {
                let Clock::Virtual(now) = self.clocks[id] else {
                    unreachable!()
                };
                queue.first().unwrap().0 - now
            })
            .min()
    }
    /// Advance every virtual clock with pending timers by the same minimum
    /// remaining delay, even when their absolute clock origins differ.
    pub fn advance_idle_virtual(&mut self) -> Vec<(TimerTicket, u32)> {
        let Some(delta) = self.virtual_delay_ms() else {
            return self.poll_ready();
        };
        let mut ready = Vec::new();
        self.virtual_by_clock.retain(|id, queue| {
            let Some(Clock::Virtual(now)) = self.clocks.get_mut(id) else {
                unreachable!()
            };
            // The minimum delta cannot pass any clock's representable deadline.
            *now += delta;
            while let Some(&(at, ticket)) = queue.first() {
                if at > *now {
                    break;
                }
                queue.pop_first();
                ready.push((ticket, self.timers.remove(&ticket).unwrap().fiber));
            }
            !queue.is_empty()
        });
        self.drain_live(&mut ready);
        ready.sort_unstable_by_key(|entry| entry.0);
        ready
    }
    pub fn next_live_deadline(&self) -> Option<Instant> {
        self.live_queue.first().map(|&(at, _)| at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_timers_pin_clocks_until_cancelled_or_fired() {
        let mut table = ClockTable::default();
        let live = table.create_live().unwrap();
        let mock = table.create_virtual(7).unwrap();
        let SleepOutcome::Parked(first) = table.schedule_sleep(live, 60000, 1).unwrap() else {
            panic!()
        };
        let SleepOutcome::Parked(second) = table.schedule_sleep(live, 120000, 2).unwrap() else {
            panic!()
        };
        let SleepOutcome::Parked(third) = table.schedule_sleep(mock, 3, 3).unwrap() else {
            panic!()
        };
        table.sweep_unreachable(BTreeSet::new());
        assert_eq!(table.count(), 2);
        assert!(table.poll_ready().is_empty());
        let deadline = table.next_live_deadline().unwrap();
        assert!(table.cancel_ticket(first));
        assert!(table.next_live_deadline().unwrap() > deadline);
        assert!(table.cancel_ticket(second));
        assert_eq!(table.next_live_deadline(), None);
        assert_eq!(table.advance_idle_virtual(), vec![(third, 3)]);
        table.sweep_unreachable(BTreeSet::new());
        assert_eq!(table.count(), 0);
        assert!(table.create_live().unwrap() > mock);
        table.next_id = u32::MAX;
        assert_eq!(table.create_live(), Err(ClockError::Overflow));
    }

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
