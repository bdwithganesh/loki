//! What the images of a prompt change for a text model.

use std::collections::BTreeMap;

use crate::EngineError;

/// Embedding rows of image tokens and the rotary positions of a prompt whose
/// tokens do not simply count up. Empty for a prompt without images.
#[derive(Debug, Clone, Default)]
pub struct PromptImages {
    /// Expert routing bias of image tokens, `[layer, expert]`, for models that
    /// have one.
    router_bias: Vec<f32>,
    /// Row per prompt position, in place of the embedding of its token.
    rows: BTreeMap<usize, Vec<f32>>,
    /// Time, row and column of the first prompt tokens. Those after them count
    /// up on all three axes.
    positions: Vec<[u32; 3]>,
}

impl PromptImages {
    pub fn new(
        embeds: &[(usize, &[f32])],
        positions: &[[u32; 3]],
        n_embd: usize,
    ) -> Result<Self, EngineError> {
        if let Some((pos, row)) = embeds.iter().find(|(_, row)| row.len() != n_embd) {
            return Err(EngineError::Inference(format!(
                "image row at position {pos} has {} values, the model takes {n_embd}",
                row.len()
            )));
        }
        Ok(Self {
            rows: embeds
                .iter()
                .map(|&(pos, row)| (pos, row.to_vec()))
                .collect(),
            positions: positions.to_vec(),
            router_bias: Vec::new(),
        })
    }

    /// Route image tokens with this bias, `[layer, expert]`.
    pub fn with_router_bias(
        mut self,
        bias: &[f32],
        layers: usize,
        experts: usize,
    ) -> Result<Self, EngineError> {
        if bias.len() != layers * experts {
            return Err(EngineError::Inference(format!(
                "the router bias of image tokens has {} values instead of {layers} * {experts}",
                bias.len()
            )));
        }
        self.router_bias = bias.to_vec();
        Ok(self)
    }

    /// See [`Self::with_router_bias`].
    pub fn router_bias(&self) -> &[f32] {
        &self.router_bias
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty() && self.positions.is_empty()
    }

    /// The embedding of the image token at `pos`.
    pub fn row(&self, pos: usize) -> Option<&[f32]> {
        self.rows.get(&pos).map(Vec::as_slice)
    }

    /// Time, row and column of the token at `pos` for the rotary embedding.
    pub fn rope_position(&self, pos: usize) -> [u32; 3] {
        if let Some(&position) = self.positions.get(pos) {
            return position;
        }
        let next = match self.positions.last() {
            Some(last) => last.iter().max().unwrap_or(&0) + 1,
            None => 0,
        };
        [next + (pos - self.positions.len()) as u32; 3]
    }

    /// Forget the tokens from `pos` on. Returns whether that changed anything.
    pub fn truncate(&mut self, pos: usize) -> bool {
        let changed = pos < self.positions.len() || self.rows.range(pos..).next().is_some();
        self.positions.truncate(pos);
        self.rows.split_off(&pos);
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_after_the_prompt_counts_up() {
        assert_eq!(PromptImages::default().rope_position(7), [7; 3]);
        // One text token, an image of 2 x 2 tokens, one text token.
        let positions = [[0; 3], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3; 3]];
        let row = [1.0, 2.0];
        let mut images = PromptImages::new(&[(1, &row)], &positions, 2).unwrap();
        assert_eq!(images.row(1), Some(&row[..]));
        assert_eq!(images.row(2), None);
        assert_eq!(images.rope_position(3), [1, 2, 1]);
        assert_eq!(images.rope_position(6), [4; 3]);
        assert_eq!(images.rope_position(9), [7; 3]);
        assert!(!images.truncate(6));
        assert!(images.truncate(1));
        assert_eq!(images.rope_position(1), [1; 3]);
        assert_eq!(images.row(1), None);
        assert!(PromptImages::new(&[(0, &row)], &[], 3).is_err());
    }
}
