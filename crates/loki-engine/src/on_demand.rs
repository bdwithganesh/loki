//! Buffers that are made when they are needed.

use crate::EngineError;

/// Buffers that only long prompts need, made for the first one.
#[derive(Default)]
pub(crate) enum OnDemand<T> {
    #[default]
    Unused,
    Ready(Box<T>),
    /// There is no memory for them.
    Failed,
}

impl<T> OnDemand<T> {
    /// The buffers: for `most` tokens or, if they do not fit into the memory, for
    /// fewer, but for no fewer than `fewest`.
    pub(crate) fn get(
        &mut self,
        fewest: usize,
        most: usize,
        new: impl Fn(usize) -> Result<T, EngineError>,
    ) -> Option<&mut T> {
        if matches!(self, Self::Unused) {
            let sizes = std::iter::successors(Some(most), |tokens| Some(tokens / 4));
            let made = sizes
                .take_while(|&tokens| tokens >= fewest.max(1))
                .find_map(|tokens| new(tokens).ok());
            *self = made.map_or(Self::Failed, |made| Self::Ready(Box::new(made)));
        }
        match self {
            Self::Ready(made) => Some(made),
            _ => None,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use loki_gguf::GgmlType;

    pub(crate) const TYPES: [GgmlType; 11] = [
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ1_M,
    ];

    /// Types that only the kernels of the standard models use.
    pub(crate) const MORE_TYPES: [GgmlType; 9] = [
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::IQ4_NL,
        GgmlType::IQ3_S,
        GgmlType::IQ2_S,
        GgmlType::IQ1_S,
        GgmlType::Q2_0,
    ];

    pub(crate) fn noise(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Random blocks whose half-precision scales are about 1/500.
    pub(crate) fn blocks(ty: GgmlType, seed: u64, values: usize) -> Vec<u8> {
        let len = values / ty.block_size() * ty.type_size();
        let mut bytes: Vec<u8> = noise(seed, len).iter().map(|v| v.to_bits() as u8).collect();
        for block in bytes.chunks_exact_mut(ty.type_size()) {
            let scales: &[usize] = match ty {
                GgmlType::Q2_K => &[80, 82],
                GgmlType::Q3_K => &[108],
                GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2],
                GgmlType::Q6_K => &[208],
                GgmlType::IQ1_M => &[],
                _ => &[0],
            };
            for &at in scales {
                block[at..at + 2].copy_from_slice(&[0x11 + at as u8, 0x18]);
            }
            if ty == GgmlType::IQ1_M {
                // The scale is spread over the upper bits of four half words.
                for (at, bits) in [(49, 0x10), (51, 0x10), (53, 0x80), (55, 0x10)] {
                    block[at] = block[at] & 0x0f | bits;
                }
            }
        }
        bytes
    }
}
