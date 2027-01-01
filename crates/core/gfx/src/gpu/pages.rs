//! Suballocated buffer pages that small buffers share.
//!
//! A destroyed buffer's slot stays retired until the submission serial that may
//! still read it has completed. A page whose slots stay empty across a release
//! cycle is dropped so burst allocations do not hold memory forever.

use std::collections::VecDeque;
use std::ops::Range;

use super::GpuError;

/// The bytes of a page that a small buffer takes.
pub struct PageSlot {
    page: usize,
    pub range: Range<usize>,
}

/// A backing buffer that small buffers share, and which of its bytes are free:
/// those from `tail` on, and the holes before it that given-back slots left.
/// Padding skipped to align a slot is reclaimed once the page empties.
struct Page<B> {
    buffer: B,
    /// Free ranges before `tail`, sorted and non-overlapping/non-adjacent.
    holes: Vec<Range<usize>>,
    tail: usize,
    /// How many slots are taken, retired ones included.
    taken: usize,
    /// Whether the page was empty at the last idle-drop pass.
    idle: bool,
}

impl<B> Page<B> {
    fn new(buffer: B) -> Page<B> {
        Page { buffer, holes: Vec::new(), tail: 0, taken: 0, idle: false }
    }

    /// `size` bytes at a multiple of `alignment` after `tail`, if they fit in
    /// `page_size`.
    fn take_tail(&mut self, page_size: usize, size: usize, alignment: usize) -> Option<usize> {
        let start = self.tail.checked_next_multiple_of(alignment)?;
        let end = start.checked_add(size)?;
        if end > page_size {
            return None;
        }
        self.tail = end;
        Some(self.took(start))
    }

    /// `size` bytes at a multiple of `alignment` in the first hole they fit in.
    fn take_hole(&mut self, size: usize, alignment: usize) -> Option<usize> {
        let (i, start, end) = self.holes.iter().enumerate().find_map(|(i, range)| {
            let start = range.start.checked_next_multiple_of(alignment)?;
            let end = start.checked_add(size)?;
            (end <= range.end).then_some((i, start, end))
        })?;
        let Range { start: before, end: after } = self.holes[i].clone();
        match (before < start, end < after) {
            (false, false) => drop(self.holes.remove(i)),
            (true, false) => self.holes[i] = before..start,
            (false, true) => self.holes[i] = end..after,
            (true, true) => {
                self.holes[i] = before..start;
                self.holes.insert(i + 1, end..after);
            }
        }
        Some(self.took(start))
    }

    fn took(&mut self, start: usize) -> usize {
        self.taken += 1;
        self.idle = false;
        start
    }

    /// Frees `range`, which a slot took.
    fn give_back(&mut self, range: Range<usize>) {
        self.taken = self.taken.saturating_sub(1);
        if self.taken == 0 {
            self.holes.clear();
            self.tail = 0;
            return;
        }
        if range.end == self.tail {
            self.tail = range.start;
            if let Some(last) = self.holes.last()
                && last.end == self.tail
            {
                self.tail = last.start;
                self.holes.pop();
            }
            return;
        }
        let i = self.holes.partition_point(|hole| hole.start < range.start);
        let joins_before = i > 0 && self.holes[i - 1].end == range.start;
        let joins_after = self.holes.get(i).is_some_and(|hole| hole.start == range.end);
        match (joins_before, joins_after) {
            (true, true) => {
                self.holes[i - 1].end = self.holes[i].end;
                self.holes.remove(i);
            }
            (true, false) => self.holes[i - 1].end = range.end,
            (false, true) => self.holes[i].start = range.start,
            (false, false) => self.holes.insert(i, range),
        }
    }
}

/// The pages that small buffers of one kind share.
pub struct Pages<B> {
    page_size: usize,
    /// By index; `None` where an idle page was dropped.
    pages: Vec<Option<Page<B>>>,
    /// The page the last slot came from, tried first so buffers created
    /// together share the same backing buffer.
    current: usize,
    /// Destroyed slots awaiting completion of submission `after`, pushed in
    /// non-decreasing `after` order.
    retired: VecDeque<(u64, PageSlot)>,
}

impl<B: Clone> Pages<B> {
    #[must_use]
    pub fn new(page_size: usize) -> Pages<B> {
        Pages { page_size, pages: Vec::new(), current: 0, retired: VecDeque::new() }
    }

    #[must_use]
    pub fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Allocates `size` bytes at a multiple of `alignment` in a page, creating
    /// a new page via `make` when none has room.
    pub fn allocate(
        &mut self,
        size: usize,
        alignment: usize,
        make: impl FnOnce(usize) -> Result<B, GpuError>,
    ) -> Result<(B, PageSlot), GpuError> {
        let alignment = alignment.max(1);
        let slot = |page: usize, offset: usize| PageSlot { page, range: offset..offset + size };
        let tails = std::iter::once(self.current).chain(0..self.pages.len()).map(|n| (n, false));
        let holes = (0..self.pages.len()).map(|n| (n, true));
        for (n, hole) in tails.chain(holes) {
            let Some(Some(page)) = self.pages.get_mut(n) else {
                continue;
            };
            let taken =
                if hole { page.take_hole(size, alignment) } else { page.take_tail(self.page_size, size, alignment) };
            if let Some(offset) = taken {
                self.current = n;
                return Ok((page.buffer.clone(), slot(n, offset)));
            }
        }
        let buffer = make(self.page_size)?;
        let mut page = Page::new(buffer.clone());
        let offset = page
            .take_tail(self.page_size, size, alignment)
            .ok_or_else(|| GpuError::invalid(format!("{size} bytes does not fit in a {}-byte page", self.page_size)))?;
        let n = self.pages.iter().position(Option::is_none).unwrap_or(self.pages.len());
        match self.pages.get_mut(n) {
            Some(empty) => *empty = Some(page),
            None => self.pages.push(Some(page)),
        }
        self.current = n;
        Ok((buffer, slot(n, offset)))
    }

    /// Defers freeing `slot` until submission `after` has completed.
    pub fn retire(&mut self, slot: PageSlot, after: u64) {
        self.retired.push_back((after, slot));
    }

    /// Reclaims slots whose submissions have completed (`<= finished`), and
    /// when `drop_idle` is set drops pages that have stayed empty since the
    /// previous idle pass.
    pub fn release(&mut self, finished: u64, drop_idle: bool) {
        self.release_with(finished, drop_idle, drop);
    }

    /// Like [`release`](Self::release), passing each dropped idle page's
    /// backing buffer to `on_drop`.
    pub fn release_with(&mut self, finished: u64, drop_idle: bool, mut on_drop: impl FnMut(B)) {
        while self.retired.front().is_some_and(|&(after, _)| after <= finished) {
            if let Some((_, PageSlot { page, range })) = self.retired.pop_front()
                && let Some(Some(page)) = self.pages.get_mut(page)
            {
                page.give_back(range);
            }
        }
        if !drop_idle {
            return;
        }
        for slot in &mut self.pages {
            if let Some(page) = slot
                && page.taken == 0
            {
                if page.idle {
                    if let Some(page) = slot.take() {
                        on_drop(page.buffer);
                    }
                } else {
                    page.idle = true;
                }
            }
        }
        while matches!(self.pages.last(), Some(None)) {
            self.pages.pop();
        }
    }

    /// Removes and yields every live backing buffer, e.g. for explicit backend
    /// teardown on `Drop`.
    pub fn drain_buffers(&mut self) -> impl Iterator<Item = B> + '_ {
        self.retired.clear();
        self.current = 0;
        self.pages.drain(..).flatten().map(|page| page.buffer)
    }

    /// Number of live backing pages currently held.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.iter().flatten().count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_slots_stay_reserved_until_their_serial_finishes() {
        let mut pages = Pages::new(1024);
        let mut next_id = 0usize;
        let mut alloc = |pages: &mut Pages<usize>, size, align| {
            pages
                .allocate(size, align, |_| {
                    let id = next_id;
                    next_id += 1;
                    Ok(id)
                })
                .expect("allocate")
        };

        let (b0, s0) = alloc(&mut pages, 512, 256);
        let (b1, s1) = alloc(&mut pages, 512, 256);
        assert_eq!(b0, b1);
        assert_eq!(s0.range, 0..512);
        assert_eq!(s1.range, 512..1024);

        // Retiring s0 at serial 2 keeps it unavailable at finished = 1.
        pages.retire(s0, 2);
        pages.release(1, true);
        let (b2, s2) = alloc(&mut pages, 1024, 256);
        assert_ne!(b2, b0, "must allocate a new page while serial 2 is still in flight");

        // Once serial 2 finishes, the retired hole in page 0 is reclaimed and reused.
        pages.release(2, false);
        let (b3, s3) = alloc(&mut pages, 512, 256);
        assert_eq!(b3, b0);
        assert_eq!(s3.range, 0..512);

        // Retiring all slots and running two idle passes drops the empty pages.
        pages.retire(s1, 3);
        pages.retire(s2, 3);
        pages.retire(s3, 3);
        pages.release(3, true);
        assert_eq!(pages.page_count(), 2, "kept warm for one idle pass");
        pages.release(3, true);
        assert_eq!(pages.page_count(), 0, "dropped after staying empty");
    }
}
