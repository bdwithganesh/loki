//! What was read once and stays at hand: in the main memory, and on the disk, where it
//! outlives the program.
//!
//! A conversation is cut into blocks of [`BLOCK`] tokens. Each block knows the one before
//! it: conversations that begin alike share their first blocks, and one that goes on only
//! adds to what is there. What a model keeps besides a row per position, such as a recurrent
//! state or a sliding window, cannot be cut. An end holds it for one position, together with
//! the rows after the last whole block.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::generate::common_prefix_len;
use crate::keeps::Keeps;
use crate::vision::IMAGE_NAME;
use crate::EngineError;

/// Tokens of a block.
pub(crate) const BLOCK: usize = 512;

/// Conversations with fewer tokens are read again just as fast.
pub(crate) const FEWEST_TOKENS: usize = 128;

/// Ends of a conversation that stay when it goes on: after its last answer, and before it
/// for a prompt that leaves out what the model thought, or asks again.
const LATEST_ENDS: usize = 2;

/// Of the ends before them, the first one in each stretch of so many tokens stays, for a
/// conversation that is changed further up. The stretches are longer if a state is large:
/// all of them take no more than a [`STATE_SHARE`]th of what the rows take.
const STRETCH: usize = 8192;
const STATE_SHARE: usize = 4;

/// Bytes per second from the memory into a slot, as slow as it may be on a common computer.
const COPY_SPEED: f64 = 4e9;

/// The beginning of a conversation, before its first block.
const START: u64 = 0;

struct Piece {
    /// The block before this one.
    before: u64,
    tokens: Vec<u32>,
    end: bool,
    /// An end after which conversations go different ways.
    shared: bool,
    /// Blocks before this one.
    depth: u32,
    bytes: usize,
    /// None if it is only on the disk.
    data: Option<Arc<Vec<u8>>>,
    on_disk: bool,
    /// The disk had no room for it. It gets another chance when it is used again.
    left_out: bool,
    /// When it was used last. A block is never older than what follows it.
    used: u64,
}

#[derive(Default)]
struct Pieces {
    by_id: HashMap<u64, Piece>,
    after: HashMap<u64, Vec<u64>>,
    memory: usize,
    disk: usize,
    clock: u64,
    last_id: u64,
    /// Grows with every [`Kept::clear`].
    epoch: u64,
    returned: u64,
}

/// Where a prompt can go on.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Place {
    /// Tokens of the prompt that need not be read.
    pub(crate) tokens: usize,
    /// Tokens at its beginning that some conversation has as well.
    pub(crate) alike: usize,
    blocks: Vec<u64>,
    /// The piece that holds the tokens after the last whole block.
    last: Option<u64>,
}

/// A part of a conversation for the slot.
pub(crate) struct Part {
    /// Position of its first row.
    pub(crate) from: usize,
    /// Tokens whose rows it holds.
    pub(crate) tokens: usize,
    pub(crate) end: bool,
    pub(crate) data: Arc<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Sizes {
    pub(crate) conversations: usize,
    pub(crate) memory: usize,
    pub(crate) memory_limit: usize,
    pub(crate) disk: usize,
    pub(crate) disk_limit: usize,
    pub(crate) returned: u64,
}

pub(crate) struct Kept {
    /// Bytes in the main memory. 0 keeps nothing.
    limit: usize,
    /// Whether the model has a state, see [`Keeps::has_state`].
    state: bool,
    /// What the model takes for a token that is named after its image.
    image_token: Option<u32>,
    pieces: Mutex<Pieces>,
    disk: Option<Disk>,
}

impl Kept {
    pub(crate) fn new(limit: usize, state: bool, disk: Option<Disk>) -> Self {
        let mut pieces = Pieces::default();
        if let Some(disk) = &disk {
            disk.load(&mut pieces);
        }
        Self {
            limit,
            state,
            image_token: None,
            pieces: Mutex::new(pieces),
            disk,
        }
    }

    /// For a model that sees images: their tokens are kept under names of their own, see
    /// [`crate::vision::PreparedVisionBatch::named`].
    pub(crate) fn with_image_token(mut self, token: Option<u32>) -> Self {
        self.image_token = token;
        self
    }

    fn pieces(&self) -> MutexGuard<'_, Pieces> {
        self.pieces.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn is_on(&self) -> bool {
        self.limit > 0
    }

    pub(crate) fn has_disk(&self) -> bool {
        self.disk.is_some()
    }

    /// Keep the conversation `tokens` of a slot. A model with a state can go on after `ends`,
    /// which may be where several conversations part.
    pub(crate) fn keep(
        &self,
        slot: &mut dyn Keeps,
        tokens: &[u32],
        ends: &[usize],
        shared: bool,
    ) -> Result<(), EngineError> {
        for &end in ends.iter().filter(|&&end| end >= FEWEST_TOKENS) {
            let mut adding = self.add(&tokens[..end]);
            while adding.missing(end) {
                let from = adding.have();
                if !adding.block(slot.copy_rows(from, from + BLOCK)?) {
                    return Ok(());
                }
            }
            let from = adding.have();
            if adding.has_end(end) {
                adding.touch(end, shared);
                continue;
            }
            let mut data = slot.copy_rows(from, end)?;
            if self.state {
                data.append(&mut slot.copy_state(end)?);
            }
            if !data.is_empty() {
                adding.end(end, data, shared);
            }
        }
        Ok(())
    }

    /// Bring the tokens of `place` into a slot, which has the first `known` ones already.
    /// False if they are lost. After an error the slot has to be emptied.
    pub(crate) fn bring(
        &self,
        slot: &mut dyn Keeps,
        prompt: &[u32],
        place: &Place,
        parts: &[Part],
        known: usize,
    ) -> Result<(), EngineError> {
        let mut state: &[u8] = &[0; size_of::<crate::keeps::Marks>()];
        for part in parts {
            let to = part.from + part.tokens;
            let bytes = slot.rows_bytes(part.from, to);
            let (rows, rest) = part.data.split_at_checked(bytes).ok_or_else(|| {
                EngineError::InvalidSnapshot("a part of the conversation is too short".into())
            })?;
            slot.paste_rows(part.from, to, rows)?;
            if self.state && part.end {
                state = rest;
            }
        }
        let mut tokens = prompt[..place.tokens].to_vec();
        for token in tokens.iter_mut().filter(|token| **token & IMAGE_NAME != 0) {
            *token = self.image_token.unwrap_or_default();
        }
        slot.resume(&tokens, known.min(place.tokens), state)
    }

    /// Where `prompt` can go on. A model without a state can stop anywhere in a
    /// conversation, others only at an end.
    pub(crate) fn find(&self, prompt: &[u32]) -> Place {
        let state = self.state;
        let pieces = self.pieces();
        let mut place = Place::default();
        let mut blocks = Vec::new();
        let mut before = START;
        loop {
            let done = blocks.len() * BLOCK;
            let rest = &prompt[done.min(prompt.len())..];
            let mut next = None;
            for &id in pieces.after.get(&before).into_iter().flatten() {
                let piece = &pieces.by_id[&id];
                let same = common_prefix_len(&piece.tokens, rest);
                let whole = same == piece.tokens.len();
                if whole && !piece.end {
                    next = Some(id);
                }
                place.alike = place.alike.max(done + same);
                let stops = if state { piece.end && whole } else { same > 0 };
                if stops && done + same > place.tokens {
                    place.tokens = done + same;
                    place.last = Some(id);
                    place.blocks.clone_from(&blocks);
                }
            }
            let Some(id) = next else {
                return place;
            };
            blocks.push(id);
            before = id;
        }
    }

    /// The parts of `place` that a slot needs which has the first `have` tokens already.
    /// None if one of them is lost; it is forgotten then.
    pub(crate) fn take(&self, place: &Place, have: usize) -> Option<Vec<Part>> {
        let first = (have / BLOCK).min(place.blocks.len());
        let ids = place.blocks[first..].iter().copied().chain(place.last);
        let mut parts = Vec::new();
        for (at, id) in ids.enumerate() {
            let data = self.data(id)?;
            let pieces = self.pieces();
            let piece = pieces.by_id.get(&id)?;
            parts.push(Part {
                from: (first + at) * BLOCK,
                tokens: piece.tokens.len(),
                end: piece.end,
                data,
            });
        }
        let mut pieces = self.pieces();
        pieces.returned += 1;
        let last = place.last.or(place.blocks.last().copied());
        pieces.touch(last?);
        self.make_room(&mut pieces);
        Some(parts)
    }

    fn data(&self, id: u64) -> Option<Arc<Vec<u8>>> {
        let bytes = {
            let pieces = self.pieces();
            let piece = pieces.by_id.get(&id)?;
            if let Some(data) = &piece.data {
                return Some(Arc::clone(data));
            }
            piece.bytes
        };
        let read = self.disk.as_ref()?.read(id, bytes);
        let mut pieces = self.pieces();
        let Ok(data) = read else {
            self.forget(&mut pieces, id);
            return None;
        };
        let data = Arc::new(data);
        if let Some(piece) = pieces.by_id.get_mut(&id) {
            if piece.data.is_none() {
                piece.data = Some(Arc::clone(&data));
                pieces.memory += bytes;
            }
        }
        Some(data)
    }

    /// Seconds that it takes to bring the parts of `place` into a slot, about.
    pub(crate) fn seconds(&self, place: &Place, have: usize) -> f64 {
        let first = (have / BLOCK).min(place.blocks.len());
        let pieces = self.pieces();
        let ids = place.blocks[first..].iter().copied().chain(place.last);
        let (mut near, mut far) = (0, 0);
        for piece in ids.filter_map(|id| pieces.by_id.get(&id)) {
            near += piece.bytes;
            if piece.data.is_none() {
                far += piece.bytes;
            }
        }
        let disk = self.disk.as_ref();
        near as f64 / COPY_SPEED + disk.map_or(0.0, |disk| far as f64 / disk.speed())
    }

    /// Begin to add a conversation. [`Adding::missing`] says which blocks are new.
    pub(crate) fn add<'a>(&'a self, tokens: &'a [u32]) -> Adding<'a> {
        let pieces = self.pieces();
        let mut before = START;
        let mut blocks = 0;
        for block in tokens.chunks_exact(BLOCK) {
            let Some(id) = pieces.child(before, block, false) else {
                break;
            };
            before = id;
            blocks += 1;
        }
        Adding {
            kept: self,
            tokens,
            before,
            blocks,
            epoch: pieces.epoch,
        }
    }

    /// Forget what was used least until the limits are met.
    fn make_room(&self, pieces: &mut Pieces) {
        while pieces.memory > self.limit {
            let Some(id) = pieces.oldest(|piece| piece.data.is_some()) else {
                break;
            };
            let on_disk = pieces.by_id[&id].on_disk;
            if on_disk {
                pieces.drop_data(id);
            } else {
                self.forget(pieces, id);
            }
        }
        let Some(disk) = &self.disk else {
            return;
        };
        while pieces.disk > disk.limit {
            let Some(id) = pieces.oldest(|piece| piece.on_disk) else {
                break;
            };
            disk.remove(id);
            let piece = pieces.by_id.get_mut(&id);
            let gone = piece.is_none_or(|piece| {
                piece.on_disk = false;
                piece.left_out = true;
                piece.data.is_none()
            });
            pieces.disk -= pieces.by_id.get(&id).map_or(0, |piece| piece.bytes);
            if gone {
                self.forget(pieces, id);
            }
        }
    }

    /// Forget a piece and all that follows it.
    fn forget(&self, pieces: &mut Pieces, id: u64) {
        let mut lost = vec![id];
        while let Some(id) = lost.pop() {
            lost.extend(pieces.after.remove(&id).into_iter().flatten());
            pieces.drop_data(id);
            let Some(piece) = pieces.by_id.remove(&id) else {
                continue;
            };
            if let Some(siblings) = pieces.after.get_mut(&piece.before) {
                siblings.retain(|&other| other != id);
                if siblings.is_empty() {
                    pieces.after.remove(&piece.before);
                }
            }
            if piece.on_disk {
                pieces.disk -= piece.bytes;
                if let Some(disk) = &self.disk {
                    disk.remove(id);
                }
            }
        }
    }

    pub(crate) fn clear(&self) {
        let mut pieces = self.pieces();
        let first = pieces.after.get(&START).cloned();
        for id in first.into_iter().flatten() {
            self.forget(&mut pieces, id);
        }
        pieces.epoch += 1;
    }

    /// Write what is new to the disk, of conversations with at least `least` tokens. `more`
    /// says whether to go on before each piece. An error says why nothing more can be written.
    pub(crate) fn write(&self, least: usize, more: impl Fn() -> bool) -> Result<(), String> {
        let Some(disk) = &self.disk else {
            return Ok(());
        };
        loop {
            let new = self.pieces().new_for_the_disk(least);
            if new.is_empty() {
                return Ok(());
            }
            for id in new {
                if !more() {
                    return Ok(());
                }
                let piece = {
                    let pieces = self.pieces();
                    let piece = pieces.by_id.get(&id).filter(|piece| !piece.left_out);
                    piece.and_then(|piece| Some((Entry::of(id, piece), piece.data.clone()?)))
                };
                // It was forgotten in the meantime.
                let Some((entry, data)) = piece else {
                    continue;
                };
                let written = disk.write(id, &entry, &data);
                written.map_err(|error| error.to_string())?;
                let mut pieces = self.pieces();
                if let Some(piece) = pieces.by_id.get_mut(&id) {
                    piece.on_disk = true;
                    pieces.disk += data.len();
                    self.make_room(&mut pieces);
                } else {
                    disk.remove(id);
                }
            }
        }
    }

    pub(crate) fn sizes(&self) -> Sizes {
        let pieces = self.pieces();
        let last = |id: &&u64| !pieces.after.contains_key(id);
        let ends: HashSet<u64> = pieces
            .by_id
            .keys()
            .filter(last)
            .map(|id| pieces.by_id[id].before)
            .collect();
        Sizes {
            conversations: ends.len(),
            memory: pieces.memory,
            memory_limit: self.limit,
            disk: pieces.disk,
            disk_limit: self.disk.as_ref().map_or(0, |disk| disk.limit),
            returned: pieces.returned,
        }
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        let pieces = self
            .pieces
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(disk) = &self.disk {
            disk.tidy(pieces);
        }
    }
}

impl Pieces {
    /// Pieces to write, each after the one before it.
    fn new_for_the_disk(&self, least: usize) -> Vec<u64> {
        let mut new = HashSet::new();
        for (&id, piece) in &self.by_id {
            if piece.depth as usize * BLOCK + piece.tokens.len() < least {
                continue;
            }
            let mut id = id;
            while let Some(piece) = self.by_id.get(&id) {
                if piece.on_disk || piece.left_out || !new.insert(id) {
                    break;
                }
                id = piece.before;
            }
        }
        let mut new: Vec<u64> = new.into_iter().collect();
        new.sort_unstable_by_key(|id| (self.by_id[id].depth, *id));
        new
    }

    fn child(&self, before: u64, tokens: &[u32], end: bool) -> Option<u64> {
        let after = self.after.get(&before)?;
        let same = |id: &&u64| {
            let piece = &self.by_id[id];
            piece.end == end && piece.tokens == tokens
        };
        after.iter().find(same).copied()
    }

    /// Tokens between the ends that stay in a conversation with this one.
    fn stretch(&self, end: u64) -> usize {
        let sizes = self.by_id.get(&end).and_then(|end| {
            let row = self.by_id.get(&end.before)?.bytes / BLOCK;
            Some((end.bytes.saturating_sub(row * end.tokens.len()), row))
        });
        let (state, row) = sizes.unwrap_or_default();
        let fair = (state * STATE_SHARE).checked_div(row).unwrap_or(0);
        STRETCH.max(fair.next_power_of_two())
    }

    /// `id` and all before it are used now.
    fn touch(&mut self, mut id: u64) {
        self.clock += 1;
        while let Some(piece) = self.by_id.get_mut(&id) {
            piece.used = self.clock;
            piece.left_out = false;
            id = piece.before;
            // A place where conversations part serves them all.
            for other in self.after.get(&id).into_iter().flatten() {
                if let Some(end) = self.by_id.get_mut(other).filter(|piece| piece.shared) {
                    end.used = self.clock;
                }
            }
        }
    }

    fn oldest(&self, which: impl Fn(&Piece) -> bool) -> Option<u64> {
        let those = self.by_id.iter().filter(|(_, piece)| which(piece));
        let age = |(id, piece): &(&u64, &Piece)| (piece.used, u32::MAX - piece.depth, !**id);
        those.min_by_key(age).map(|(&id, _)| id)
    }

    fn drop_data(&mut self, id: u64) {
        let data = self.by_id.get_mut(&id).and_then(|piece| piece.data.take());
        self.memory -= data.map_or(0, |data| data.len());
    }
}

/// A conversation that is being added, see [`Kept::add`].
pub(crate) struct Adding<'a> {
    kept: &'a Kept,
    tokens: &'a [u32],
    before: u64,
    blocks: usize,
    epoch: u64,
}

impl Adding<'_> {
    /// Tokens whose whole blocks are kept.
    pub(crate) fn have(&self) -> usize {
        self.blocks * BLOCK
    }

    /// Whether the next whole block ends at or before `tokens`.
    pub(crate) fn missing(&self, tokens: usize) -> bool {
        self.have() + BLOCK <= tokens.min(self.tokens.len())
    }

    /// Add the rows of the next block. False if there is no use in going on.
    pub(crate) fn block(&mut self, rows: Vec<u8>) -> bool {
        let tokens = &self.tokens[self.have()..self.have() + BLOCK];
        let Some(id) = self.piece(tokens.to_vec(), rows, None) else {
            return false;
        };
        self.before = id;
        self.blocks += 1;
        true
    }

    /// Whether there is an end after `tokens` already.
    pub(crate) fn has_end(&self, tokens: usize) -> bool {
        let pieces = self.kept.pieces();
        let rest = &self.tokens[self.have()..tokens];
        pieces.child(self.before, rest, true).is_some()
    }

    /// The end after `tokens` is used again.
    pub(crate) fn touch(&self, tokens: usize, shared: bool) {
        let rest = self.tokens[self.have()..tokens].to_vec();
        self.piece(rest, Vec::new(), Some(shared));
    }

    /// Add an end after `tokens`, of which all whole blocks are there. Without a state, the
    /// ends before are of no use any more.
    pub(crate) fn end(&self, tokens: usize, data: Vec<u8>, shared: bool) {
        let state = self.kept.state;
        let rest = self.tokens[self.have()..tokens].to_vec();
        let Some(id) = self.piece(rest, data, Some(shared)) else {
            return;
        };
        let mut pieces = self.kept.pieces();
        // All ends that this conversation has passed: where, which, and whether others need it.
        let mut passed = Vec::new();
        let mut before = self.before;
        loop {
            let block = pieces.by_id.get(&before);
            let depth = block.map_or(0, |piece| piece.depth + 1) as usize;
            let rest = &self.tokens[(depth * BLOCK).min(tokens)..tokens];
            for &other in pieces.after.get(&before).into_iter().flatten() {
                let piece = &pieces.by_id[&other];
                if other != id && piece.end && rest.starts_with(&piece.tokens) {
                    passed.push((depth * BLOCK + piece.tokens.len(), other, piece.shared));
                }
            }
            let Some(block) = block else {
                break;
            };
            before = block.before;
        }
        passed.sort_unstable_by(|a, b| b.cmp(a));
        let stretch = pieces.stretch(id);
        let most = if state { LATEST_ENDS } else { 1 };
        let mut newer = 1;
        for (index, &(at, other, shared)) in passed.iter().enumerate() {
            if shared {
                continue;
            }
            let older = passed.get(index + 1).map_or(0, |older| older.0);
            let first = state && at / stretch > older / stretch;
            if newer >= most && !first {
                self.kept.forget(&mut pieces, other);
            }
            newer += 1;
        }
    }

    fn piece(&self, tokens: Vec<u32>, data: Vec<u8>, end: Option<bool>) -> Option<u64> {
        let kept = self.kept;
        let mut pieces = kept.pieces();
        let there = self.before == START || pieces.by_id.contains_key(&self.before);
        if pieces.epoch != self.epoch || !there || data.len() > kept.limit {
            return None;
        }
        if let Some(id) = pieces.child(self.before, &tokens, end.is_some()) {
            if let Some(piece) = pieces.by_id.get_mut(&id) {
                piece.shared |= end == Some(true);
            }
            pieces.touch(id);
            return Some(id);
        }
        pieces.last_id += 1;
        let id = pieces.last_id;
        let bytes = data.len();
        let depth = pieces
            .by_id
            .get(&self.before)
            .map_or(0, |piece| piece.depth + 1);
        let piece = Piece {
            before: self.before,
            tokens,
            end: end.is_some(),
            shared: end == Some(true),
            depth,
            bytes,
            data: Some(Arc::new(data)),
            on_disk: false,
            left_out: false,
            used: 0,
        };
        pieces.by_id.insert(id, piece);
        pieces.after.entry(self.before).or_default().push(id);
        pieces.memory += bytes;
        pieces.touch(id);
        kept.make_room(&mut pieces);
        pieces.by_id.contains_key(&id).then_some(id)
    }
}

const MAGIC: &[u8; 8] = b"LOKIKEEP";
const INDEX: &str = "index";
const LOCK: &str = "lock";

/// A folder with the pieces of one model. Only one program at a time uses it.
pub(crate) struct Disk {
    folder: PathBuf,
    limit: usize,
    /// Says what the files are. Entries are only added, so that a crash loses the last one
    /// at most.
    index: Mutex<Option<File>>,
    /// Bytes per second.
    speed: Mutex<f64>,
    _lock: File,
}

/// What the index says about a piece. Without tokens and bytes: it is gone.
struct Entry {
    id: u64,
    before: u64,
    end: bool,
    shared: bool,
    bytes: u64,
    tokens: Vec<u32>,
}

impl Entry {
    fn of(id: u64, piece: &Piece) -> Self {
        Self {
            id,
            before: piece.before,
            end: piece.end,
            shared: piece.shared,
            bytes: piece.bytes as u64,
            tokens: piece.tokens.clone(),
        }
    }

    fn gone(id: u64) -> Self {
        Self {
            id,
            before: START,
            end: false,
            shared: false,
            bytes: 0,
            tokens: Vec::new(),
        }
    }

    fn encode(&self) -> Vec<u8> {
        let kind = u32::from(self.end) | u32::from(self.shared) << 1;
        let mut bytes = Vec::with_capacity(40 + self.tokens.len() * 4);
        bytes.extend((self.tokens.len() as u32).to_le_bytes());
        bytes.extend(kind.to_le_bytes());
        for number in [self.id, self.before, self.bytes] {
            bytes.extend(number.to_le_bytes());
        }
        bytes.extend(self.tokens.iter().flat_map(|token| token.to_le_bytes()));
        bytes.extend(checksum(&bytes).to_le_bytes());
        bytes
    }

    /// The first entry of `bytes`, which is moved behind it.
    fn decode(bytes: &mut &[u8]) -> Option<Self> {
        let number = |at: usize| Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?));
        let long = |at: usize| Some(u64::from_le_bytes(*bytes.get(at..)?.first_chunk()?));
        let count = number(0)? as usize;
        let kind = number(4)?;
        let size = 32 + count.checked_mul(4)?;
        if count > BLOCK || long(size)? != checksum(&bytes[..size]) {
            return None;
        }
        let tokens = bytes[32..size].chunks_exact(4);
        let entry = Self {
            id: long(8)?,
            before: long(16)?,
            end: kind & 1 > 0,
            shared: kind & 2 > 0,
            bytes: long(24)?,
            tokens: tokens
                .filter_map(|token| token.first_chunk().copied().map(u32::from_le_bytes))
                .collect(),
        };
        *bytes = &bytes[size + 8..];
        Some(entry)
    }
}

impl Disk {
    /// Use the folder `name` in `parent` for at most `limit` bytes, together with what other
    /// models have there. None if another program uses it.
    pub(crate) fn open(parent: &Path, name: &str, limit: u64) -> std::io::Result<Option<Self>> {
        let folder = parent.join(name);
        fs::create_dir_all(&folder)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
        }
        let lock = File::create(folder.join(LOCK))?;
        if lock.try_lock().is_err() {
            return Ok(None);
        }
        let others = leave_half(parent, name, limit);
        Ok(Some(Self {
            folder,
            limit: usize::try_from(limit - others).unwrap_or(usize::MAX),
            index: Mutex::new(None),
            speed: Mutex::new(1.5e9),
            _lock: lock,
        }))
    }

    fn file(&self, id: u64) -> PathBuf {
        self.folder.join(format!("{id:016x}.part"))
    }

    fn speed(&self) -> f64 {
        *self.speed.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn load(&self, pieces: &mut Pieces) {
        let index = fs::read(self.folder.join(INDEX)).unwrap_or_default();
        let mut sizes: HashMap<u64, u64> = HashMap::new();
        for file in fs::read_dir(&self.folder).into_iter().flatten().flatten() {
            let path = file.path();
            let name = path.file_stem().and_then(|name| name.to_str());
            let id = name.and_then(|name| u64::from_str_radix(name, 16).ok());
            let part = path.extension().is_some_and(|kind| kind == "part");
            if let Some(id) = id.filter(|_| part) {
                sizes.insert(id, file.metadata().map_or(0, |about| about.len()));
            } else if path.extension().is_some_and(|kind| kind == "new") {
                let _ = fs::remove_file(path);
            }
        }
        let mut entries: Vec<Entry> = Vec::new();
        let mut gone = HashSet::new();
        let mut rest = index.strip_prefix(MAGIC).unwrap_or_default();
        while let Some(entry) = Entry::decode(&mut rest) {
            if entry.bytes > 0 {
                entries.push(entry);
            } else {
                gone.insert(entry.id);
            }
        }
        for entry in entries {
            let there = sizes.get(&entry.id) == Some(&(entry.bytes + HEAD as u64));
            let before = pieces.by_id.get(&entry.before);
            let follows = entry.before == START || before.is_some_and(|before| !before.end);
            if gone.contains(&entry.id) || !there || !follows {
                continue;
            }
            let depth = before.map_or(0, |before| before.depth + 1);
            pieces.clock += 1;
            pieces.last_id = pieces.last_id.max(entry.id);
            pieces.disk += entry.bytes as usize;
            let piece = Piece {
                before: entry.before,
                tokens: entry.tokens,
                end: entry.end,
                shared: entry.shared,
                depth,
                bytes: entry.bytes as usize,
                data: None,
                on_disk: true,
                left_out: false,
                used: 0,
            };
            pieces.by_id.insert(entry.id, piece);
            pieces.after.entry(entry.before).or_default().push(entry.id);
            // The index has the pieces in the order of their use.
            pieces.touch(entry.id);
        }
        for id in sizes.keys().filter(|id| !pieces.by_id.contains_key(id)) {
            let _ = fs::remove_file(self.file(*id));
        }
        self.tidy(pieces);
    }

    /// Write the index anew: only what is there, the longest unused first.
    fn tidy(&self, pieces: &Pieces) {
        let mut there: Vec<(&u64, &Piece)> = pieces
            .by_id
            .iter()
            .filter(|(_, piece)| piece.on_disk)
            .collect();
        // Within one use a block comes before what follows it.
        there.sort_unstable_by_key(|(_, piece)| (piece.used, piece.depth));
        let mut order = Vec::with_capacity(there.len());
        let mut done = HashSet::new();
        for (&id, _) in &there {
            // What is before it was used later, but has to be known first.
            let mut chain = vec![id];
            while let Some(piece) = chain.last().and_then(|id| pieces.by_id.get(id)) {
                if piece.before == START || done.contains(&piece.before) {
                    break;
                }
                chain.push(piece.before);
            }
            order.extend(chain.into_iter().rev().filter(|&id| done.insert(id)));
        }
        let mut bytes = MAGIC.to_vec();
        for id in order {
            bytes.extend(Entry::of(id, &pieces.by_id[&id]).encode());
        }
        let mut index = self.index.lock().unwrap_or_else(PoisonError::into_inner);
        *index = None;
        let path = self.folder.join(INDEX);
        let new = self.folder.join("index.new");
        let written = fs::write(&new, bytes).and_then(|()| fs::rename(&new, &path));
        if written.is_ok() {
            *index = OpenOptions::new().append(true).open(path).ok();
        }
    }

    fn note(&self, entry: &Entry) -> std::io::Result<()> {
        let mut index = self.index.lock().unwrap_or_else(PoisonError::into_inner);
        let index = index.as_mut();
        let index = index.ok_or_else(|| std::io::Error::other("the index cannot be written"))?;
        index.write_all(&entry.encode())
    }

    fn write(&self, id: u64, entry: &Entry, data: &[u8]) -> std::io::Result<()> {
        let path = self.file(id);
        let new = path.with_extension("new");
        let mut file = File::create(&new)?;
        let written = file
            .write_all(&head(id, data))
            .and_then(|()| file.write_all(data));
        drop(file);
        let kept = written.and_then(|()| fs::rename(&new, &path));
        if let Err(error) = kept {
            let _ = fs::remove_file(&new);
            return Err(error);
        }
        self.note(entry)
    }

    fn read(&self, id: u64, bytes: usize) -> std::io::Result<Vec<u8>> {
        let begin = Instant::now();
        let mut file = File::open(self.file(id))?;
        let mut first = [0; HEAD];
        file.read_exact(&mut first)?;
        let mut data = Vec::with_capacity(bytes);
        file.take(bytes as u64).read_to_end(&mut data)?;
        if data.len() != bytes || first != head(id, &data) {
            return Err(std::io::Error::other("the file is damaged"));
        }
        if bytes > 1 << 20 {
            let mut speed = self.speed.lock().unwrap_or_else(PoisonError::into_inner);
            let now = bytes as f64 / begin.elapsed().as_secs_f64().max(1e-6);
            *speed = *speed * 0.7 + now * 0.3;
        }
        Ok(data)
    }

    fn remove(&self, id: u64) {
        // Without the file the entry says nothing, so an error here does no harm.
        let _ = fs::remove_file(self.file(id));
        let _ = self.note(&Entry::gone(id));
    }
}

/// Bytes before the data of a file.
const HEAD: usize = 24;

fn head(id: u64, data: &[u8]) -> [u8; HEAD] {
    let mut head = [0; HEAD];
    head[..8].copy_from_slice(MAGIC);
    head[8..16].copy_from_slice(&id.to_le_bytes());
    head[16..].copy_from_slice(&checksum(data).to_le_bytes());
    head
}

/// Finds damaged files at the speed of the memory. It is no protection against people who
/// can write to the folder.
fn checksum(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut lanes = [1u64, 2, 3, 4].map(|lane| lane.wrapping_mul(PRIME));
    let (chunks, rest) = bytes.as_chunks::<32>();
    for chunk in chunks {
        let (words, _) = chunk.as_chunks::<8>();
        for (lane, word) in lanes.iter_mut().zip(words) {
            let mixed = (*lane ^ u64::from_le_bytes(*word)).wrapping_mul(PRIME);
            *lane = mixed ^ (mixed >> 32);
        }
    }
    let rest = rest.iter().map(|&byte| u64::from(byte) + 1);
    let all = lanes.into_iter().chain(rest).chain([bytes.len() as u64]);
    all.fold(0, |sum, next| {
        let mixed = (sum ^ next).wrapping_mul(PRIME);
        mixed ^ (mixed >> 29)
    })
}

/// Remove the folders of other models, the longest unused first, until they leave at least
/// half of `limit`. Returns the bytes of those that stay.
fn leave_half(parent: &Path, name: &str, limit: u64) -> u64 {
    let mut others = Vec::new();
    for folder in fs::read_dir(parent).into_iter().flatten().flatten() {
        let path = folder.path();
        if folder.file_name() == name || !path.join(LOCK).is_file() {
            continue;
        }
        let files = fs::read_dir(&path).into_iter().flatten().flatten();
        let sizes = files.filter_map(|file| Some(file.metadata().ok()?.len()));
        let used = fs::metadata(path.join(INDEX)).and_then(|index| index.modified());
        others.push((used.ok(), sizes.sum::<u64>(), path));
    }
    others.sort();
    let mut bytes: u64 = others.iter().map(|(_, size, _)| size).sum();
    for (_, size, path) in others {
        if bytes <= limit / 2 {
            break;
        }
        // One that is in use stays.
        let unused = File::open(path.join(LOCK)).is_ok_and(|lock| lock.try_lock().is_ok());
        if unused && fs::remove_dir_all(&path).is_ok() {
            bytes -= size;
        }
    }
    bytes.min(limit / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn talk(start: u32, tokens: usize) -> Vec<u32> {
        (start..).take(tokens).collect()
    }

    /// Add `tokens` with 1 byte per token and `state` bytes per end.
    fn add(kept: &Kept, tokens: &[u32], ends: &[usize], state: usize) {
        for &end in ends {
            let mut adding = kept.add(&tokens[..end]);
            while adding.missing(end) {
                let from = adding.have();
                let rows = tokens[from..from + BLOCK].iter().map(|&t| t as u8);
                if !adding.block(rows.collect()) {
                    return;
                }
            }
            if !adding.has_end(end) {
                let rows = tokens[adding.have()..end].iter().map(|&t| t as u8);
                let data = rows.chain(std::iter::repeat_n(9, state)).collect();
                adding.end(end, data, false);
            }
        }
    }

    fn bytes(kept: &Kept, prompt: &[u32], state: usize) -> Option<Vec<u8>> {
        let place = kept.find(prompt);
        let parts = kept.take(&place, 0)?;
        let mut rows = Vec::new();
        for part in parts {
            assert_eq!(part.from, rows.len());
            let state = if part.end { state } else { 0 };
            rows.extend(&part.data[..part.data.len() - state]);
        }
        rows.truncate(place.tokens);
        Some(rows)
    }

    fn folder(name: &str) -> PathBuf {
        let name = format!("loki-kept-{name}-{}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&folder);
        folder
    }

    #[test]
    fn a_model_without_a_state_goes_on_anywhere() {
        let kept = Kept::new(1 << 20, false, None);
        let long = talk(0, 1500);
        add(&kept, &long, &[1500], 0);
        for tokens in [100, 512, 900, 1300, 1500] {
            let prompt = [&long[..tokens], &[7_000_000; 9]].concat();
            let place = kept.find(&prompt);
            assert_eq!((place.tokens, place.alike), (tokens, tokens));
            let expected: Vec<u8> = long[..tokens].iter().map(|&t| t as u8).collect();
            assert_eq!(bytes(&kept, &prompt, 0).unwrap(), expected);
        }
        assert_eq!(kept.find(&[5; 600]), Place::default());
        // What a slot has already is left out.
        let place = kept.find(&long);
        let parts = kept.take(&place, 1100).unwrap();
        assert_eq!((parts.len(), parts[0].from), (1, 1024));
    }

    #[test]
    fn a_model_with_a_state_goes_on_at_an_end() {
        let kept = Kept::new(1 << 20, true, None);
        let long = talk(0, 1500);
        add(&kept, &long, &[700, 1500], 10);
        let prompt = [&long[..1400], &[7_000_000; 9]].concat();
        let place = kept.find(&prompt);
        assert_eq!((place.tokens, place.alike), (700, 1400));
        assert_eq!(kept.find(&long).tokens, 1500);
        assert_eq!(kept.find(&long[..699]).tokens, 0);
        assert_eq!(bytes(&kept, &prompt, 10).unwrap().len(), 700);
    }

    #[test]
    fn conversations_that_begin_alike_share_their_blocks() {
        let kept = Kept::new(1 << 20, false, None);
        let first = talk(0, 1100);
        let second = [&first[..1030], &talk(5000, 200)].concat();
        add(&kept, &first, &[1100], 0);
        assert_eq!(kept.sizes().memory, 1100);
        add(&kept, &second, &[1230], 0);
        assert_eq!(kept.sizes().memory, 1100 + 206);
        // One that goes on adds the rest, and its old end is of no use any more.
        let longer = [&first[..], &talk(8000, 700)].concat();
        add(&kept, &longer, &[1800], 0);
        assert_eq!(kept.sizes().memory, 1800 + 206);
    }

    #[test]
    fn only_the_latest_ends_and_the_shared_ones_stay() {
        let kept = Kept::new(1 << 20, true, None);
        let long = talk(0, 3000);
        let mut adding = kept.add(&long[..100]);
        assert!(!adding.missing(100));
        adding.end(100, vec![0; 110], true);
        adding = kept.add(&long);
        assert_eq!(adding.have(), 0);
        for end in [600, 1200, 1300, 2000, 2600] {
            add(&kept, &long, &[end], 10);
        }
        let at = |tokens: usize| kept.find(&long[..tokens]).tokens;
        assert_eq!([at(3000), at(2599), at(1999)], [2600, 2000, 100]);
        assert_eq!(at(99), 0);
    }

    #[test]
    fn a_long_conversation_can_be_changed_further_up() {
        let long = talk(0, 40_000);
        let turns: Vec<usize> = (1..=20).map(|turn| turn * 2000).collect();
        let ends = |state: usize| {
            let kept = Kept::new(1 << 30, true, None);
            add(&kept, &long, &turns, state);
            let places = turns.iter().map(|&at| kept.find(&long[..at]).tokens);
            let mut places: Vec<_> = places.filter(|&at| at > 0).collect();
            places.dedup();
            places
        };
        assert_eq!(ends(100), [10_000, 18_000, 26_000, 34_000, 38_000, 40_000]);
        // A state as large as the rows of 8000 tokens is worth it four times less often.
        assert_eq!(ends(8000), [34_000, 38_000, 40_000]);
    }

    #[test]
    fn the_longest_unused_make_room() {
        let kept = Kept::new(3000, false, None);
        let talks: Vec<_> = (0..4).map(|at| talk(at * 10_000, 900)).collect();
        for talk in &talks[..3] {
            add(&kept, talk, &[900], 0);
        }
        // The first one is used again, so the second one has to go.
        assert!(bytes(&kept, &talks[0], 0).is_some());
        add(&kept, &talks[3], &[900], 0);
        let found = talks.iter().map(|talk| kept.find(talk).tokens);
        assert_eq!(found.collect::<Vec<_>>(), [900, 0, 900, 900]);
        assert!(kept.sizes().memory <= 3000);
        // Too large for all of the memory.
        add(&kept, &talk(90_000, 100), &[100], 5000);
        assert_eq!(kept.find(&talk(90_000, 100)).tokens, 0);
    }

    #[test]
    fn the_disk_outlives_the_program() {
        let folder = folder("outlive");
        let open = || Disk::open(&folder, "model", 1 << 20).unwrap();
        let long = talk(0, 1500);
        let expected: Vec<u8> = long.iter().map(|&t| t as u8).collect();
        {
            let kept = Kept::new(1 << 20, true, open());
            add(&kept, &long, &[700, 1500], 10);
            kept.write(0, || true).unwrap();
            assert_eq!(kept.sizes().disk, 1024 + 188 + 476 + 20);
            // Another program does not get it.
            assert!(open().is_none());
        }
        let kept = Kept::new(600, true, open());
        assert_eq!(kept.sizes().memory, 0);
        assert_eq!(bytes(&kept, &long, 10).unwrap(), expected);
        // The memory is short, so most of it is only on the disk again.
        assert!(kept.sizes().memory <= 600);
        assert_eq!(bytes(&kept, &long, 10).unwrap(), expected);
        kept.clear();
        assert_eq!((kept.sizes().disk, kept.sizes().conversations), (0, 0));
        drop(kept);
        let kept = Kept::new(600, true, open());
        assert_eq!(kept.find(&long), Place::default());
        drop(kept);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_crash_and_damaged_files_lose_no_more_than_they_must() {
        let folder = folder("crash");
        let open = || Disk::open(&folder, "model", 1 << 20).unwrap();
        let long = talk(0, 1500);
        let kept = Kept::new(1 << 20, false, open());
        add(&kept, &long, &[1500], 0);
        kept.write(0, || true).unwrap();
        let index = folder.join("model").join(INDEX);
        let whole = fs::read(&index).unwrap();
        drop(kept);
        // The last entry was cut off.
        fs::write(&index, &whole[..whole.len() - 3]).unwrap();
        let kept = Kept::new(1 << 20, false, open());
        assert_eq!(kept.find(&long).tokens, 1024);
        drop(kept);
        let parts = || fs::read_dir(folder.join("model")).unwrap().flatten();
        let parts = || parts().filter(|file| file.path().extension().is_some());
        assert_eq!(parts().count(), 2);
        // A file that says something else is not used, nor what follows it.
        let first = folder.join("model").join(format!("{:016x}.part", 1));
        let mut data = fs::read(&first).unwrap();
        data[100] ^= 1;
        fs::write(&first, data).unwrap();
        let kept = Kept::new(1 << 20, false, open());
        assert_eq!(kept.find(&long).tokens, 1024);
        assert!(bytes(&kept, &long, 0).is_none());
        assert_eq!(kept.find(&long).tokens, 0);
        assert_eq!(parts().count(), 0);
        drop(kept);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_disk_has_a_limit_for_all_models() {
        let folder = folder("limit");
        let kept = Kept::new(1 << 20, false, Disk::open(&folder, "one", 2000).unwrap());
        for at in 0..5 {
            add(&kept, &talk(at * 10_000, 600), &[600], 0);
            kept.write(0, || true).unwrap();
        }
        assert!(kept.sizes().disk <= 2000);
        assert_eq!(kept.sizes().memory, 3000);
        drop(kept);
        // Another model gets at least half of it.
        let disk = Disk::open(&folder, "two", 2000).unwrap().unwrap();
        assert_eq!(disk.limit, 2000);
        assert!(!folder.join("one").exists());
        drop(disk);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn what_was_cleared_does_not_come_back() {
        let kept = Kept::new(1 << 20, false, None);
        let long = talk(0, 600);
        let mut adding = kept.add(&long);
        kept.clear();
        assert!(!adding.block(vec![1; BLOCK]));
        assert_eq!(kept.sizes().memory, 0);
    }

    #[test]
    fn entries_of_the_index_are_checked() {
        let entry = Entry {
            id: 7,
            before: 3,
            end: true,
            shared: false,
            bytes: 99,
            tokens: vec![1, 2, 3],
        };
        let mut bytes = entry.encode();
        let again = Entry::decode(&mut &bytes[..]).unwrap();
        assert_eq!((again.id, again.before, again.bytes), (7, 3, 99));
        assert!(again.end && !again.shared);
        assert_eq!(again.tokens, [1, 2, 3]);
        assert!(Entry::decode(&mut &bytes[..bytes.len() - 1]).is_none());
        bytes[10] ^= 4;
        assert!(Entry::decode(&mut &bytes[..]).is_none());
        assert_ne!(checksum(&[0; 5]), checksum(&[0; 6]));
        assert_ne!(checksum(&[0; 32]), checksum(&[0; 64]));
    }
}
