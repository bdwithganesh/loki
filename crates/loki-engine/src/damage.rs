//! Damages model files for tests: a server has to go on when somebody gives it such a file,
//! so loading one is an error, or a model that says something else, and never a panic.

use std::panic::{catch_unwind, AssertUnwindSafe};

use loki_gguf::{GgufBuilder, GgufFile, Value};

/// Tries `use_it` with the bytes of `runs` damaged versions of `file`, always the same ones
/// for the same `seed`. Returns how many of them still worked. Panics with a list of those
/// that made `use_it` panic. The intact file has to work.
pub fn endure<T, E: std::fmt::Display>(
    file: &GgufFile,
    seed: u64,
    runs: usize,
    use_it: impl Fn(Vec<u8>) -> Result<T, E>,
) -> usize {
    let bytes = with_entry(file, |_, value| Some(value.clone()));
    if let Err(err) = use_it(bytes.clone()) {
        panic!("the intact file does not work: {err}");
    }
    let header = GgufFile::from_bytes(bytes.clone()).expect("an intact file");
    let header = header.data_offset();
    let mut dice = Dice::new(seed);
    let mut works = 0;
    let mut bad = Vec::new();
    for run in 0..runs {
        let (what, damaged) = if run % 2 == 0 {
            damage_an_entry(file, &mut dice)
        } else {
            damage_bytes(&bytes, header, &mut dice)
        };
        match catch_unwind(AssertUnwindSafe(|| use_it(damaged).is_ok())) {
            Ok(ok) => works += usize::from(ok),
            Err(_) => bad.push(what),
        }
    }
    assert!(bad.is_empty(), "these panic:\n{}", bad.join("\n"));
    works
}

/// Numbers that look random and are the same in each run.
struct Dice(u64);

impl Dice {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % end.max(1)
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// Another value of the same type, or of another one.
fn other_value(value: &Value, dice: &mut Dice) -> Value {
    if dice.below(8) == 0 {
        return if dice.below(2) == 0 {
            Value::U32(7)
        } else {
            Value::Bool(true)
        };
    }
    let whole = value.as_u64().unwrap_or(1);
    let number = dice.pick(&[
        whole.wrapping_add(1),
        whole.wrapping_sub(1),
        whole.wrapping_mul(2),
        whole / 2,
        0,
        1,
        3,
        1 << 20,
        i32::MAX as u64,
        u64::from(u32::MAX),
    ]);
    match value {
        Value::U32(_) => Value::U32(number as u32),
        Value::I32(_) => Value::I32(number as i32),
        Value::U64(_) => Value::U64(dice.pick(&[number, u64::MAX, 1 << 62])),
        Value::F32(_) => Value::F32(dice.pick(&[0.0, -1.0, 1e-30, 1e30, f32::NAN, f32::INFINITY])),
        Value::Bool(is) => Value::Bool(!is),
        Value::String(text) => Value::String(text.chars().skip(1).collect()),
        Value::Array { ty, values } if !values.is_empty() => {
            let mut values = values.clone();
            let at = dice.below(values.len());
            match dice.below(4) {
                0 => drop(values.remove(at)),
                1 => values.push(values[at].clone()),
                2 => values.clear(),
                // An element keeps its type, as the file says it once for all.
                _ => {
                    let other = other_value(&values[at], dice);
                    if other.type_id() == *ty {
                        values[at] = other;
                    }
                }
            }
            Value::Array { ty: *ty, values }
        }
        _ => Value::U32(number as u32),
    }
}

/// The file with one entry that is missing or has another value.
fn damage_an_entry(file: &GgufFile, dice: &mut Dice) -> (String, Vec<u8>) {
    let keys: Vec<&String> = file.metadata().keys().collect();
    // Most of them in what describes the model, as there are many others about its words.
    let arch = file.architecture().unwrap_or_default();
    let is_own = |key: &&String| key.starts_with(arch);
    let own: Vec<&String> = keys.iter().copied().filter(is_own).collect();
    let key = if own.is_empty() || dice.below(4) == 0 {
        dice.pick(&keys)
    } else {
        dice.pick(&own)
    };
    let missing = dice.below(8) == 0;
    let other = (!missing).then(|| other_value(&file.metadata()[key], dice));
    let what = match &other {
        Some(value) => format!("{key} = {}", value.display_short()),
        None => format!("without {key}"),
    };
    let change = |name: &str, value: &Value| {
        if name == key {
            other.clone()
        } else {
            Some(value.clone())
        }
    };
    (what, with_entry(file, change))
}

/// The bytes of a file whose entries are what `change` makes of them.
fn with_entry(file: &GgufFile, change: impl Fn(&str, &Value) -> Option<Value>) -> Vec<u8> {
    let mut builder = GgufBuilder::new();
    for (name, value) in file.metadata() {
        if let Some(value) = change(name, value) {
            builder.add_metadata(name, value);
        }
    }
    for tensor in file.tensors() {
        let bytes = file.tensor_bytes_of(tensor).expect("an intact tensor");
        builder.add_tensor(&tensor.name, &tensor.dims, tensor.ty, bytes.to_vec());
    }
    builder.build().expect("a file with other values")
}

/// The file with a few other bytes before the weights, which begin at `header`, or cut off.
fn damage_bytes(bytes: &[u8], header: usize, dice: &mut Dice) -> (String, Vec<u8>) {
    let mut bytes = bytes.to_vec();
    if dice.below(6) == 0 {
        bytes.truncate(dice.below(bytes.len()));
        return (format!("cut to {} bytes", bytes.len()), bytes);
    }
    let at = dice.below(header);
    let end = header.min(at + dice.pick(&[1, 1, 4, 8]));
    for byte in &mut bytes[at..end] {
        let near = [byte.wrapping_add(1), byte.wrapping_sub(1)];
        *byte = dice.pick(&[0, 1, 0x7f, 0xff, near[0], near[1]]);
    }
    (format!("bytes {at}..{end} = {:?}", &bytes[at..end]), bytes)
}
