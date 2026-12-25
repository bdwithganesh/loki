//! A check that every text runner takes image rows the same way.

/// Image rows that equal the embedding of `$token` must act like that token:
/// in the prompt, also if its beginning is there already, after a rewind behind the
/// image, and not at all after a rewind in front of it. `$extra` is what the runner takes besides the rows.
macro_rules! assert_image_rows_act_like_token {
    ($runner:expr, $gguf:expr, $prompt:expr, $token:expr $(, $extra:expr)?) => {{
        let (runner, prompt) = (&mut $runner, $prompt);
        let row = $gguf.tensor_row_f32("token_embd.weight", $token as usize).unwrap();
        let mut replaced = prompt.to_vec();
        replaced[2..4].fill($token);
        let end = prompt.len();
        let close = |got: &[f32], want: &[f32]| {
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-4 * largest.max(1.0))
        };
        runner.reset();
        let plain = runner.prefill_batch(prompt, 0, true).unwrap().unwrap();
        runner.reset();
        let want = runner.prefill_batch(&replaced, 0, true).unwrap().unwrap();
        let want_next = runner.forward_token(prompt[0], end).unwrap().to_vec();
        assert!(!close(&plain, &want), "the test needs tokens that matter");

        runner.reset();
        let rows = [(2, &row[..]), (3, &row[..])];
        let got = runner
            .prefill_with_images(prompt, 0, true, &rows $(, $extra)?)
            .unwrap()
            .unwrap();
        assert!(close(&got, &want), "image rows in the prompt");
        runner.rewind(end - 1).unwrap();
        let got = runner.forward_token(prompt[end - 1], end - 1).unwrap().to_vec();
        assert!(close(&got, &want), "image rows after a rewind");
        let got = runner.forward_token(prompt[0], end).unwrap().to_vec();
        assert!(close(&got, &want_next), "text after the image");
        runner.rewind(1).unwrap();
        let got = runner.prefill_batch(&prompt[1..], 1, true).unwrap().unwrap();
        assert!(close(&got, &plain), "image rows must not outlive a rewind");
        // A cache has the text before the image, a part of the image, or all of it.
        for known in [2, 3, end - 1] {
            runner.reset();
            let begin = &prompt[..known];
            runner.prefill_with_images(begin, 0, false, &rows $(, $extra)?).unwrap();
            let got = runner
                .prefill_with_images(&prompt[known..], known, true, &rows $(, $extra)?)
                .unwrap()
                .unwrap();
            assert!(close(&got, &want), "an image after {known} tokens");
            // A model that cannot go back reads all of it again.
            runner.rewind(end - 1).unwrap();
            let got = runner.forward_token(prompt[end - 1], end - 1).unwrap().to_vec();
            assert!(close(&got, &want), "a rewind after {known} tokens");
        }
        runner.reset();
        let short = [(2, &row[1..])];
        assert!(runner.prefill_with_images(prompt, 0, true, &short $(, $extra)?).is_err());
    }};
}
pub(crate) use assert_image_rows_act_like_token;
