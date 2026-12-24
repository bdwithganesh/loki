//! Copies of a conversation for outside of its slot, see [`crate::kept`].

use crate::EngineError;

/// A runner whose conversation can be copied and continued elsewhere.
///
/// It has rows, which belong to positions and do not change any more, and maybe a state,
/// which it overwrites while it advances.
pub(crate) trait Keeps {
    /// Two runners understand each other's copies if this is the same.
    fn layout(&mut self) -> String;

    /// Whether it has more than rows. It can go on only where a copy of its state was made.
    fn has_state(&mut self) -> bool;

    /// Bytes of the rows of the positions `from..to`; `from` begins a block.
    fn rows_bytes(&mut self, from: usize, to: usize) -> usize;

    fn copy_rows(&mut self, from: usize, to: usize) -> Result<Vec<u8>, EngineError>;

    /// The runner is of no use until [`Self::resume`].
    fn paste_rows(&mut self, from: usize, to: usize, bytes: &[u8]) -> Result<(), EngineError>;

    /// Positions of which it has the state.
    fn ends(&self) -> Vec<usize>;

    /// The state at one of the [`Self::ends`].
    fn copy_state(&mut self, pos: usize) -> Result<Vec<u8>, EngineError>;

    /// Go on after `tokens`, whose rows are there. The first `known` of them it has read
    /// itself.
    fn resume(&mut self, tokens: &[u32], known: usize, state: &[u8]) -> Result<(), EngineError>;

    /// The position that it gets to if it has to go back to `pos`.
    fn reach(&self, pos: usize) -> usize;
}

fn wrong_size() -> EngineError {
    EngineError::InvalidSnapshot("the copy of the conversation has another size".into())
}

/// Two runners that share the layers of a model.
pub(crate) struct Both<'a>(pub(crate) &'a mut dyn Keeps, pub(crate) &'a mut dyn Keeps);

impl Keeps for Both<'_> {
    fn layout(&mut self) -> String {
        format!("{} and {}", self.0.layout(), self.1.layout())
    }

    fn has_state(&mut self) -> bool {
        self.0.has_state() || self.1.has_state()
    }

    fn rows_bytes(&mut self, from: usize, to: usize) -> usize {
        self.0.rows_bytes(from, to) + self.1.rows_bytes(from, to)
    }

    fn copy_rows(&mut self, from: usize, to: usize) -> Result<Vec<u8>, EngineError> {
        let mut rows = self.0.copy_rows(from, to)?;
        rows.append(&mut self.1.copy_rows(from, to)?);
        Ok(rows)
    }

    fn paste_rows(&mut self, from: usize, to: usize, bytes: &[u8]) -> Result<(), EngineError> {
        let first = self.0.rows_bytes(from, to);
        let (first, second) = bytes.split_at_checked(first).ok_or_else(wrong_size)?;
        self.0.paste_rows(from, to, first)?;
        self.1.paste_rows(from, to, second)
    }

    fn ends(&self) -> Vec<usize> {
        let mut ends = self.0.ends();
        let others = self.1.ends();
        ends.retain(|end| others.contains(end));
        ends
    }

    fn copy_state(&mut self, pos: usize) -> Result<Vec<u8>, EngineError> {
        let first = self.0.copy_state(pos)?;
        let mut state = (first.len() as u64).to_le_bytes().to_vec();
        state.extend(first);
        state.append(&mut self.1.copy_state(pos)?);
        Ok(state)
    }

    fn resume(&mut self, tokens: &[u32], known: usize, state: &[u8]) -> Result<(), EngineError> {
        let (first, rest) = state.split_first_chunk().ok_or_else(wrong_size)?;
        let first = usize::try_from(u64::from_le_bytes(*first)).map_err(|_| wrong_size())?;
        let (first, second) = rest.split_at_checked(first).ok_or_else(wrong_size)?;
        self.0.resume(tokens, known, first)?;
        self.1.resume(tokens, known, second)
    }

    fn reach(&self, pos: usize) -> usize {
        let first = self.0.reach(pos);
        let second = self.1.reach(first);
        // Both have to get there.
        if second == first || self.0.reach(second) == second {
            second
        } else {
            0
        }
    }
}

/// What a runner knows about its state besides the numbers in it.
pub(crate) type Marks = [u32; 3];

const MARKS: usize = size_of::<Marks>();

fn split_marks(state: &[u8]) -> Result<(Marks, &[u8]), EngineError> {
    let (first, state) = state.split_at_checked(MARKS).ok_or_else(wrong_size)?;
    let mut marks = Marks::default();
    for (mark, bytes) in marks.iter_mut().zip(first.as_chunks().0) {
        *mark = u32::from_le_bytes(*bytes);
    }
    Ok((marks, state))
}

fn marks_bytes(marks: Marks) -> Vec<u8> {
    marks.iter().flat_map(|mark| mark.to_le_bytes()).collect()
}

/// Numbers that may be seen as bytes.
pub(crate) trait Plain: Copy {}
impl Plain for f32 {}
impl Plain for i32 {}
impl Plain for i8 {}
impl Plain for half::f16 {}

pub(crate) fn as_bytes<T: Plain>(numbers: &mut [T]) -> &mut [u8] {
    let bytes = size_of_val(numbers);
    // SAFETY: every byte of such numbers is initialized, every pattern of bytes is one of
    // them, and bytes may be anywhere.
    unsafe { std::slice::from_raw_parts_mut(numbers.as_mut_ptr().cast(), bytes) }
}

/// Rows in the main memory.
pub(crate) enum HostRows<'a> {
    /// `.1` numbers for every `.2` positions that are complete: it grows with the
    /// conversation.
    Growing(&'a mut Vec<f32>, usize, usize),
    /// Has room for all positions, of `.1` bytes.
    Fixed(&'a mut [u8], usize),
}

impl HostRows<'_> {
    fn bytes(&self, from: usize, to: usize) -> usize {
        match self {
            Self::Growing(_, width, group) => (to / group - from / group) * width * 4,
            Self::Fixed(_, width) => (to - from) * width,
        }
    }

    fn copy(&mut self, from: usize, to: usize) -> Option<&[u8]> {
        match self {
            Self::Growing(rows, width, group) => {
                let range = from / *group * *width..to / *group * *width;
                Some(as_bytes(rows.get_mut(range)?))
            }
            Self::Fixed(rows, width) => rows.get(from * *width..to * *width),
        }
    }

    fn paste(&mut self, from: usize, to: usize, bytes: &[u8]) -> Option<()> {
        let rows = match self {
            Self::Growing(rows, width, group) => {
                let (from, to) = (from / *group * *width, to / *group * *width);
                if rows.len() < from {
                    return None;
                }
                rows.resize(to.max(rows.len()), 0.0);
                as_bytes(&mut rows[from..to])
            }
            Self::Fixed(rows, width) => rows.get_mut(from * *width..to * *width)?,
        };
        rows.copy_from_slice(bytes);
        Some(())
    }
}

/// A runner that has its conversation in the main memory.
pub(crate) trait InMemory {
    fn rows(&mut self) -> Vec<HostRows<'_>>;

    /// What it overwrites while it advances, as far as it counts at `pos`. None if it has
    /// nothing like that.
    fn state(&mut self, pos: usize, marks: Marks) -> Option<Vec<&mut [u8]>>;

    fn marks(&self) -> Marks {
        Marks::default()
    }

    fn at(&self) -> usize;

    /// The conversation `tokens` is there now.
    fn go_on(&mut self, tokens: &[u32], marks: Marks);

    /// Whether it can go back to `pos` without a copy of its state.
    fn winds_back(&self, pos: usize) -> bool;
}

/// A runner in the main memory.
pub(crate) struct Memory<'a, T>(pub(crate) &'a mut T);

impl<T: InMemory> Keeps for Memory<'_, T> {
    fn layout(&mut self) -> String {
        let mut widths = Vec::new();
        for rows in self.0.rows() {
            widths.push(match rows {
                HostRows::Growing(_, width, group) => (width * 4, group),
                HostRows::Fixed(_, width) => (width, 1),
            });
        }
        let state = self.0.state(0, Marks::default());
        format!("memory {:?} {widths:?}", state.map(|state| state.len()))
    }

    fn has_state(&mut self) -> bool {
        self.0.state(0, Marks::default()).is_some()
    }

    fn rows_bytes(&mut self, from: usize, to: usize) -> usize {
        self.0.rows().iter().map(|rows| rows.bytes(from, to)).sum()
    }

    fn copy_rows(&mut self, from: usize, to: usize) -> Result<Vec<u8>, EngineError> {
        let mut all = Vec::with_capacity(self.rows_bytes(from, to));
        for mut rows in self.0.rows() {
            all.extend_from_slice(rows.copy(from, to).ok_or_else(wrong_size)?);
        }
        Ok(all)
    }

    fn paste_rows(&mut self, from: usize, to: usize, bytes: &[u8]) -> Result<(), EngineError> {
        let mut rest = bytes;
        for mut rows in self.0.rows() {
            let (now, later) = rest
                .split_at_checked(rows.bytes(from, to))
                .ok_or_else(wrong_size)?;
            rows.paste(from, to, now).ok_or_else(wrong_size)?;
            rest = later;
        }
        rest.is_empty().then_some(()).ok_or_else(wrong_size)
    }

    fn ends(&self) -> Vec<usize> {
        vec![self.0.at()]
    }

    fn copy_state(&mut self, pos: usize) -> Result<Vec<u8>, EngineError> {
        if pos != self.0.at() {
            return Err(EngineError::InvalidSnapshot("no state is there".into()));
        }
        let marks = self.0.marks();
        let mut all = marks_bytes(marks);
        for part in self.0.state(pos, marks).into_iter().flatten() {
            all.extend_from_slice(part);
        }
        Ok(all)
    }

    fn resume(&mut self, tokens: &[u32], _known: usize, state: &[u8]) -> Result<(), EngineError> {
        let (marks, mut rest) = split_marks(state)?;
        for part in self.0.state(tokens.len(), marks).into_iter().flatten() {
            let (now, later) = rest.split_at_checked(part.len()).ok_or_else(wrong_size)?;
            part.copy_from_slice(now);
            rest = later;
        }
        if !rest.is_empty() {
            return Err(wrong_size());
        }
        for rows in self.0.rows() {
            if let HostRows::Growing(rows, width, group) = rows {
                rows.truncate(tokens.len() / group * width);
            }
        }
        self.0.go_on(tokens, marks);
        Ok(())
    }

    fn reach(&self, pos: usize) -> usize {
        if pos >= self.0.at() {
            self.0.at()
        } else if self.0.winds_back(pos) {
            pos
        } else {
            0
        }
    }
}

#[cfg(feature = "gpu")]
pub(crate) use gpu::{InVram, Rows, Vram};

#[cfg(feature = "gpu")]
mod gpu {
    use std::sync::mpsc;

    use super::{marks_bytes, split_marks, wrong_size, Keeps, Marks};
    use crate::gpu_checkpoint::Checkpoints;
    use crate::gpu_context::Resize;
    use crate::EngineError;

    /// A buffer with `bytes` for every `positions` positions, from the byte `at` on.
    pub(crate) struct Rows<'a> {
        pub(crate) buffer: &'a wgpu::Buffer,
        pub(crate) at: u64,
        pub(crate) bytes: u64,
        pub(crate) positions: usize,
    }

    impl<'a> Rows<'a> {
        pub(crate) fn new(buffer: &'a wgpu::Buffer, bytes: u64) -> Self {
            Self::of_groups(buffer, bytes, 1)
        }

        pub(crate) fn of_groups(buffer: &'a wgpu::Buffer, bytes: u64, positions: usize) -> Self {
            Self {
                buffer,
                at: 0,
                bytes,
                positions: positions.max(1),
            }
        }

        /// Where the rows of `from..to` are. A group that has only begun counts.
        fn range(&self, from: usize, to: usize) -> Piece<'a> {
            let first = (from / self.positions) as u64;
            let last = to.div_ceil(self.positions) as u64;
            Piece {
                buffer: self.buffer,
                at: self.at + first * self.bytes,
                bytes: (last - first) * self.bytes,
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Piece<'a> {
        buffer: &'a wgpu::Buffer,
        at: u64,
        bytes: u64,
    }

    /// A runner that has its conversation in buffers of the GPU.
    pub(crate) trait InVram {
        fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue);

        fn rows(&self) -> Vec<Rows<'_>>;

        /// What it overwrites while it advances, with the bytes that count at `pos`.
        fn state(&self, _pos: usize, _marks: Marks) -> Vec<(&wgpu::Buffer, u64)> {
            Vec::new()
        }

        /// What it knows about its state besides the buffers.
        fn marks(&self) -> Marks {
            Marks::default()
        }

        fn checkpoints(&self) -> Option<&Checkpoints> {
            None
        }

        fn at(&self) -> usize;

        /// The buffers hold the conversation `tokens` now, of which it has read the first
        /// `known` itself.
        fn go_on(&mut self, tokens: &[u32], known: usize, marks: Marks);

        /// Whether it can go back to `pos` without a copy of its state.
        fn winds_back(&self, _pos: usize) -> bool {
            self.checkpoints().is_none()
        }
    }

    /// A runner on the GPU.
    pub(crate) struct Vram<'a, T>(pub(crate) &'a mut T);

    impl<T: InVram> Keeps for Vram<'_, T> {
        fn layout(&mut self) -> String {
            let rows = self.0.rows();
            let rows = rows.iter().map(|row| (row.bytes, row.positions));
            let state = self.0.state(0, Marks::default()).len();
            format!("gpu {state} {:?}", rows.collect::<Vec<_>>())
        }

        fn has_state(&mut self) -> bool {
            self.0.checkpoints().is_some()
        }

        fn rows_bytes(&mut self, from: usize, to: usize) -> usize {
            let bytes = |rows: &Rows<'_>| rows.range(from, to).bytes as usize;
            self.0.rows().iter().map(bytes).sum()
        }

        fn copy_rows(&mut self, from: usize, to: usize) -> Result<Vec<u8>, EngineError> {
            let rows = self.0.rows();
            let pieces: Vec<_> = rows.iter().map(|rows| rows.range(from, to)).collect();
            read(self.0.gpu(), &pieces, Vec::new())
        }

        fn paste_rows(&mut self, from: usize, to: usize, bytes: &[u8]) -> Result<(), EngineError> {
            let rows = self.0.rows();
            let pieces: Vec<_> = rows.iter().map(|rows| rows.range(from, to)).collect();
            write(self.0.gpu(), &pieces, bytes)
        }

        fn ends(&self) -> Vec<usize> {
            let saved = self.0.checkpoints().map(Checkpoints::positions);
            let mut ends = saved.unwrap_or_default();
            ends.retain(|&end| end < self.0.at());
            ends.push(self.0.at());
            ends
        }

        fn copy_state(&mut self, pos: usize) -> Result<Vec<u8>, EngineError> {
            let saved = self.0.checkpoints().and_then(|saved| saved.get(pos));
            let marks = match saved {
                Some((_, marks)) if pos != self.0.at() => marks,
                _ if pos == self.0.at() => self.0.marks(),
                _ => return Err(EngineError::InvalidSnapshot("no state is there".into())),
            };
            let mut state: Vec<Piece<'_>> = Vec::new();
            for (at, (buffer, bytes)) in self.0.state(pos, marks).into_iter().enumerate() {
                let copy = saved.filter(|_| pos != self.0.at());
                let buffer = copy.map_or(buffer, |(copies, _)| &copies[at]);
                state.push(Piece {
                    buffer,
                    at: 0,
                    bytes,
                });
            }
            read(self.0.gpu(), &state, marks_bytes(marks))
        }

        fn resume(
            &mut self,
            tokens: &[u32],
            known: usize,
            state: &[u8],
        ) -> Result<(), EngineError> {
            let (marks, state) = split_marks(state)?;
            let buffers = self.0.state(tokens.len(), marks);
            let pieces = buffers.into_iter().map(|(buffer, bytes)| Piece {
                buffer,
                at: 0,
                bytes,
            });
            write(self.0.gpu(), &pieces.collect::<Vec<_>>(), state)?;
            self.0.go_on(tokens, known, marks);
            Ok(())
        }

        fn reach(&self, pos: usize) -> usize {
            if pos >= self.0.at() {
                self.0.at()
            } else if self.0.winds_back(pos) {
                pos
            } else {
                let saved = self.0.checkpoints().map(Checkpoints::positions);
                let before = saved.into_iter().flatten().filter(|&saved| saved <= pos);
                before.max().unwrap_or(0)
            }
        }
    }

    /// Add the bytes of `pieces` to `out`.
    fn read(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        pieces: &[Piece<'_>],
        mut out: Vec<u8>,
    ) -> Result<Vec<u8>, EngineError> {
        let bytes: u64 = pieces.iter().map(|piece| piece.bytes).sum();
        if bytes == 0 {
            return Ok(out);
        }
        let staging = Resize::begin(device, queue).readback(bytes)?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-copy-out"),
        });
        let mut to = 0;
        for piece in pieces.iter().filter(|piece| piece.bytes > 0) {
            encoder.copy_buffer_to_buffer(piece.buffer, piece.at, &staging, to, piece.bytes);
            to += piece.bytes;
        }
        queue.submit(Some(encoder.finish()));
        let (sender, mapped) = mpsc::channel();
        let slice = staging.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        let failed = |why: String| EngineError::Inference(format!("copy from the GPU: {why}"));
        let result = mapped.recv().map_err(|error| failed(error.to_string()))?;
        result.map_err(|error| failed(error.to_string()))?;
        out.reserve_exact(bytes as usize);
        out.extend_from_slice(&slice.get_mapped_range());
        staging.unmap();
        Ok(out)
    }

    fn write(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        pieces: &[Piece<'_>],
        bytes: &[u8],
    ) -> Result<(), EngineError> {
        let expected: u64 = pieces.iter().map(|piece| piece.bytes).sum();
        if bytes.len() as u64 != expected {
            return Err(wrong_size());
        }
        let mut rest = bytes;
        for piece in pieces.iter().filter(|piece| piece.bytes > 0) {
            let (now, later) = rest.split_at(piece.bytes as usize);
            queue.write_buffer(piece.buffer, piece.at, now);
            rest = later;
        }
        // Gives the staging memory back.
        queue.submit(None);
        let _ = device.poll(wgpu::Maintain::Wait);
        Ok(())
    }
}
