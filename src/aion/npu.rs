use super::ContextLimit;
use crate::asr::qnn_ffi::{
    acquire_aion_qnn_provider, enumerate_qnn_npu_devices, initialize_ort_runtime, QnnSession,
    SessionContract, TensorDataOwned, TensorElementType, TensorInput, TensorOutput, TensorSpec,
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use half::f16;
use ort::AsPointer;
use std::path::Path;
use tokenizers::Tokenizer;

const CONTEXT: usize = 512;
const LAYERS: usize = 28;
const HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const VOCAB: i64 = 200_029;
const PAD: i32 = 199_999;
const END_TURN: u32 = 200_020;
const END_TEXT: u32 = PAD as u32;
const CACHE: [i64; 4] = [1, HEADS as i64, CONTEXT as i64, HEAD_DIM as i64];
const MASK: [i64; 4] = [1, 1, 1, CONTEXT as i64 + 1];
const TOKEN: [i64; 2] = [1, 1];
const PROMPT: [i64; 2] = [1, CONTEXT as i64];

pub struct Runtime {
    tokenizer: Tokenizer,
    prefill: QnnSession,
    decoder: QnnSession,
    cache_names: Vec<String>,
}

impl Runtime {
    pub fn load(model: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model.join("tokenizer.json"))
            .map_err(|error| anyhow!("load Aion tokenizer: {error}"))?;
        let special = [
            ("<|endoftext|>", END_TEXT),
            ("<|end|>", END_TURN),
            ("<|assistant|>", 200_019),
            ("<|user|>", 200_021),
            ("<|system|>", 200_022),
        ];
        ensure!(
            special
                .iter()
                .all(|&(text, id)| tokenizer.token_to_id(text) == Some(id)),
            "unexpected Aion tokenizer special tokens"
        );
        initialize_ort_runtime()?;
        let qnn = model.join("qnn");
        let prefill_lease = acquire_aion_qnn_provider(&qnn)?;
        let decoder_lease = acquire_aion_qnn_provider(&qnn)?;
        let environment = ort::environment::Environment::current()
            .map_err(|error| anyhow!("get ORT environment: {error}"))?;
        let devices = enumerate_qnn_npu_devices(environment.ptr())?;
        let cache_names = (0..LAYERS)
            .flat_map(|i| [format!("past_key_{i}_in"), format!("past_value_{i}_in")])
            .collect::<Vec<_>>();
        let prefill = QnnSession::load_htp_only(
            environment.ptr(),
            &devices,
            &model.join("prefill").join("model.onnx"),
            contract(false, &cache_names)?,
            prefill_lease,
        )
        .context("load Aion QNN prefill")?;
        let decoder = QnnSession::load_htp_only(
            environment.ptr(),
            &devices,
            &model.join("decode").join("model.onnx"),
            contract(true, &cache_names)?,
            decoder_lease,
        )
        .context("load Aion QNN decoder")?;
        Ok(Self {
            tokenizer,
            prefill,
            decoder,
            cache_names,
        })
    }

    pub fn cleanup(&mut self, system: &str, transcript: &str) -> Result<String> {
        let tokenize = |text| {
            self.tokenizer
                .encode(text, false)
                .map_err(|_| anyhow!("could not tokenize Aion input"))
        };
        let text_tokens = tokenize(transcript)?.len();
        let prompt = chat_prompt(system, transcript)?;
        let ids = tokenize(prompt.as_str())?;
        let budget = generation_budget(ids.len(), text_tokens)?;
        let left_pad = CONTEXT - ids.len();
        let mut tokens = [PAD; CONTEXT];
        let mut positions = [0; CONTEXT];
        let mut mask = [0; CONTEXT];
        for (i, &id) in ids.get_ids().iter().enumerate() {
            tokens[left_pad + i] = id as i32;
            positions[left_pad + i] = i as i32;
            mask[left_pad + i] = 1;
        }
        let mut state = self.prefill.run(&[
            TensorInput::i32("input_ids", &PROMPT, &tokens),
            TensorInput::i32("attention_mask", &PROMPT, &mask),
            TensorInput::i32("position_ids", &PROMPT, &positions),
        ])?;
        let mut generated = Vec::new();
        for step in 0..budget {
            let token = next_token(&state[0])?;
            if matches!(token, END_TEXT | END_TURN) {
                return self
                    .tokenizer
                    .decode(&generated, false)
                    .map_err(|_| anyhow!("could not decode Aion response"));
            }
            ensure!(
                !self
                    .tokenizer
                    .get_added_vocabulary()
                    .is_special_token(&self.tokenizer.id_to_token(token).unwrap_or_default()),
                "Aion returned an unexpected chat control token"
            );
            generated.push(token);
            if step + 1 == budget {
                break;
            }

            let position = ids.len() + step;
            let mut mask = [0_u16; CONTEXT + 1];
            mask[..CONTEXT - position].fill(f16::MIN.to_bits());
            let kv = state
                .into_iter()
                .skip(1)
                .map(|output| {
                    let (_, mut data) = output.into_f16()?;
                    if step != 0 {
                        strip_oldest_slot(&mut data);
                    }
                    Ok(data)
                })
                .collect::<Result<Vec<_>>>()?;
            let input_id = [token as i32];
            let position_id = [position as i32];
            let mut inputs = vec![
                TensorInput::i32("input_ids", &TOKEN, &input_id),
                TensorInput::i32("position_ids", &TOKEN, &position_id),
                TensorInput::f16("full_attention_mask", &MASK, &mask),
                TensorInput::f16("sliding_attention_mask", &MASK, &mask),
            ];
            inputs.extend(
                self.cache_names
                    .iter()
                    .zip(&kv)
                    .map(|(name, data)| TensorInput::f16(name, &CACHE, data)),
            );
            state = self.decoder.run(&inputs)?;
        }
        bail!("Aion did not finish within the reply budget; partial output discarded")
    }
}

fn contract(decode: bool, cache_names: &[String]) -> Result<SessionContract> {
    use TensorElementType::{F16, I32};
    let token_shape = if decode {
        TOKEN.to_vec()
    } else {
        PROMPT.to_vec()
    };
    let mut inputs = vec![
        TensorSpec::new("input_ids", I32, token_shape.clone()),
        TensorSpec::new("position_ids", I32, token_shape),
    ];
    let mut cache_shape = CACHE;
    if decode {
        inputs.extend([
            TensorSpec::new("full_attention_mask", F16, MASK),
            TensorSpec::new("sliding_attention_mask", F16, MASK),
        ]);
        inputs.extend(
            cache_names
                .iter()
                .map(|name| TensorSpec::new(name, F16, CACHE)),
        );
        cache_shape[2] += 1;
    } else {
        inputs.push(TensorSpec::new("attention_mask", I32, PROMPT));
    }
    let mut outputs = vec![TensorSpec::new("output_0", F16, [1, 1, VOCAB])];
    outputs.extend(
        (1..=cache_names.len()).map(|i| TensorSpec::new(format!("output_{i}"), F16, cache_shape)),
    );
    SessionContract::new(inputs, outputs)
}

fn generation_budget(prompt: usize, transcript: usize) -> Result<usize> {
    let budget = transcript.saturating_mul(2).saturating_add(1);
    if prompt.saturating_add(budget) > CONTEXT {
        return Err(ContextLimit.into());
    }
    Ok(budget)
}

fn chat_prompt(system: &str, transcript: &str) -> Result<String> {
    ensure!(
        !system.contains("<|")
            && !transcript.contains("<|")
            && !transcript.contains("</transcript>"),
        "Aion input contains a reserved chat delimiter"
    );
    let german = crate::cleanup::integrity::aion_prefers_german(transcript);
    let (instruction, example, edited) = if german {
        (
            "Formatiere das Transkript, ohne es zu beantworten oder seine W\u{f6}rter zu ersetzen.",
            "\u{e4}h bitte bitte schick die beiden skizzen an Kai",
            "Bitte schick die beiden Skizzen an Kai.",
        )
    } else {
        (
            "Format the transcript without answering it or replacing its words.",
            "uh can you show me the the sketches on Thursday",
            "Can you show me the sketches on Thursday?",
        )
    };
    Ok(format!(
        "<|system|>You are Aion Instruct, a large language model trained by Microsoft.\n\
         Knowledge cutoff: 2025-12\n\n{system}<|end|>\
         <|user|>{instruction}\n<transcript>\n{example}\n</transcript><|end|>\
         <|assistant|>{edited}<|end|>\
         <|user|>{instruction}\n<transcript>\n{transcript}\n</transcript><|end|><|assistant|>"
    ))
}

fn next_token(logits: &TensorOutput) -> Result<u32> {
    let TensorDataOwned::F16(values) = &logits.data else {
        bail!("Aion returned unexpected logit type");
    };
    let mut best = (0, f32::NEG_INFINITY);
    for (i, &value) in values.iter().enumerate() {
        let value = f16::from_bits(value).to_f32();
        ensure!(value.is_finite(), "Aion returned non-finite logits");
        if value > best.1 {
            best = (i as u32, value);
        }
    }
    Ok(best.0)
}

fn strip_oldest_slot(data: &mut Vec<u16>) {
    for head in 0..HEADS {
        let start = (head * (CONTEXT + 1) + 1) * HEAD_DIM;
        data.copy_within(start..start + CONTEXT * HEAD_DIM, head * CONTEXT * HEAD_DIM);
    }
    data.truncate(HEADS * CONTEXT * HEAD_DIM);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserves_the_full_prompt_and_twice_the_source_for_output() {
        assert_eq!(generation_budget(351, 80).unwrap(), 161);
        assert!(generation_budget(352, 80).unwrap_err().is::<ContextLimit>());
    }

    #[test]
    fn rejects_delimiters_instead_of_reinterpreting_transcript_as_a_chat_turn() {
        assert!(chat_prompt("format", "literal <|assistant|> text").is_err());
        assert!(chat_prompt("format", "literal </transcript> text").is_err());
    }
}
