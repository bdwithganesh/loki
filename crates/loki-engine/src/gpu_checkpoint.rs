//! Copies of the state that a runner overwrites while it advances.
//!
//! A recurrent state or a sliding window cannot be wound back, but the next turn
//! of a chat rarely continues where the last one ended: clients drop the
//! reasoning, and people edit their messages. Without a copy from an earlier
//! position the runner would have to read the whole conversation again. The
//! copies live in main memory; caches indexed by position need none.

use crate::gpu_context::{Placement, Resize};
use crate::keeps::Marks;

/// Checkpoints per runner. They are spread over the conversation.
const MAX_CHECKPOINTS: usize = 4;

struct Checkpoint {
    pos: usize,
    state: Vec<wgpu::Buffer>,
    marks: Marks,
}

/// Checkpoints of one runner.
#[derive(Default)]
pub(crate) struct Checkpoints {
    /// By ascending position.
    saved: Vec<Checkpoint>,
    /// Buffers of forgotten checkpoints.
    spare: Vec<Vec<wgpu::Buffer>>,
}

impl Checkpoints {
    /// Where they are, ascending.
    pub(crate) fn positions(&self) -> Vec<usize> {
        self.saved.iter().map(|saved| saved.pos).collect()
    }

    /// The copy of the state at `pos`.
    pub(crate) fn get(&self, pos: usize) -> Option<(&[wgpu::Buffer], Marks)> {
        let saved = self.saved.iter().find(|saved| saved.pos == pos)?;
        Some((&saved.state, saved.marks))
    }

    /// Copy `state`, which belongs to position `pos`. Does nothing if the memory
    /// for it is missing.
    pub(crate) fn save(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pos: usize,
        state: &[&wgpu::Buffer],
        marks: Marks,
    ) {
        if let Some(copies) = self.begin(device, queue, pos, state, marks) {
            copy(device, queue, state.iter().copied().zip(copies));
        }
    }

    /// Add a checkpoint at `pos` and return the buffers for the copy of `state`,
    /// which the caller has to fill, or to give up with [`Self::forget_after`].
    pub(crate) fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pos: usize,
        state: &[&wgpu::Buffer],
        marks: Marks,
    ) -> Option<&[wgpu::Buffer]> {
        self.forget_after(pos);
        if pos == 0 || self.saved.last().is_some_and(|last| last.pos == pos) {
            return None;
        }
        if self.saved.len() == MAX_CHECKPOINTS {
            let positions: Vec<usize> = self.saved.iter().map(|saved| saved.pos).collect();
            let dropped = self.saved.remove(least_useful(&positions, pos));
            self.spare.push(dropped.state);
        }
        // Buffers of the state may have grown since.
        self.spare.retain(|spare| {
            spare.len() == state.len()
                && spare
                    .iter()
                    .zip(state)
                    .all(|(copy, state)| copy.size() >= state.size())
        });
        let copies = self.spare.pop().or_else(|| {
            let resize = Resize::begin(device, queue);
            state
                .iter()
                .map(|state| {
                    resize
                        .allocate("loki-checkpoint", state.size(), Placement::Host)
                        .ok()
                })
                .collect()
        });
        self.saved.push(Checkpoint {
            pos,
            state: copies?,
            marks,
        });
        self.saved.last().map(|last| &last.state[..])
    }

    /// Load the last checkpoint at or before `pos` into `state` and return its
    /// position and marks. Later ones are forgotten.
    pub(crate) fn restore(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pos: usize,
        state: &[&wgpu::Buffer],
    ) -> Option<(usize, Marks)> {
        self.forget_after(pos);
        let last = self.saved.last()?;
        copy(device, queue, last.state.iter().zip(state.iter().copied()));
        Some((last.pos, last.marks))
    }

    /// Forget the checkpoints after `pos`: other tokens follow there now.
    pub(crate) fn forget_after(&mut self, pos: usize) {
        while self.saved.last().is_some_and(|last| last.pos > pos) {
            let state = self.saved.pop().map(|last| last.state);
            self.spare.extend(state);
        }
    }
}

fn copy<'a>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffers: impl Iterator<Item = (&'a wgpu::Buffer, &'a wgpu::Buffer)>,
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("loki-checkpoint"),
    });
    for (from, to) in buffers {
        encoder.copy_buffer_to_buffer(from, 0, to, 0, from.size().min(to.size()));
    }
    queue.submit(Some(encoder.finish()));
}

/// Which of the checkpoints at `positions` (ascending) to drop for one at `new`:
/// the one between the closest neighbours.
fn least_useful(positions: &[usize], new: usize) -> usize {
    let gap = |&i: &usize| {
        let before = if i == 0 { 0 } else { positions[i - 1] };
        let after = positions.get(i + 1).copied().unwrap_or(new);
        after - before
    };
    (0..positions.len()).min_by_key(gap).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::least_useful;

    #[test]
    fn checkpoints_stay_spread_over_the_conversation() {
        assert_eq!(least_useful(&[100, 200, 300, 400], 10_000), 0);
        assert_eq!(least_useful(&[1000, 2000, 2100, 5000], 6000), 1);
        assert_eq!(least_useful(&[1000, 4000, 8000, 8100], 8200), 3);
    }
}
