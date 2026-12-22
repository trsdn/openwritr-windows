use crate::{
    asr, cleanup::FallbackReason, enhance, model_manager::ModelManager, paths, settings::Settings,
};
use anyhow::{Context, Result};
use serde_json::json;
use std::io::Write;

pub fn run(check_aion: bool) -> Result<()> {
    let runtime_dir = asr::verify_runtime_installation().context("verify native runtime")?;
    ModelManager::verify_embedded_manifest().context("verify model manifest")?;
    let data_dir = verify_writable_data_directory()?;
    let hardware = asr::whisper_hardware_status().context("inspect Whisper NPU hardware")?;

    let autostart_backend = crate::autostart::backend();
    let autostart = match autostart_backend.state() {
        Ok(state) => json!({ "backend": autostart_backend.kind(), "state": state.label() }),
        Err(error) => json!({
            "backend": autostart_backend.kind(),
            "state": "error",
            "error": error.to_string(),
        }),
    };

    let mut report = json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "architecture": std::env::consts::ARCH,
        "runtime_directory": runtime_dir,
        "model_manifest": "ok",
        "data_directory": data_dir,
        "whisper_npu_hardware": hardware,
        "autostart": autostart,
    });
    if check_aion {
        report["aion_qnn"] = verify_aion_cleanup()?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn verify_aion_cleanup() -> Result<serde_json::Value> {
    use crate::cleanup::EnhanceOutcome;

    let mut settings = Settings::default();
    settings.enhance.provider = "local_aion".into();
    settings.enhance.mode = crate::settings::EnhanceMode::Always;
    for (source, expected) in [
        (
            "I can send that to Alex next week uh probably on Tuesday morning",
            "I can send that to Alex next week, probably on Tuesday morning.",
        ),
        (
            "Wir k\u{f6}nnen das heute nicht liefern",
            "Wir k\u{f6}nnen das heute nicht liefern.",
        ),
    ] {
        let outcome = enhance::enhance_outcome(source, &settings, || true);
        anyhow::ensure!(
            matches!(&outcome, Some(EnhanceOutcome::Enhanced { text, .. }) if text == expected),
            "Aion QNN did not clean up the synthetic sample: {outcome:?}"
        );
    }
    let oversized = "Please send the status report to Sam. ".repeat(120);
    let outcome = enhance::enhance_outcome(&oversized, &settings, || true);
    anyhow::ensure!(
        outcome
            == Some(EnhanceOutcome::raw_fallback(
                &oversized,
                FallbackReason::LocalContextLimit
            )),
        "Aion did not retain the full transcript on context overflow: {outcome:?}"
    );
    Ok(json!({ "status": "ok", "provider": "QNN HTP", "synthetic_cases": 3 }))
}

fn verify_writable_data_directory() -> Result<std::path::PathBuf> {
    let directory = paths::data_dir();
    std::fs::create_dir_all(&directory)
        .with_context(|| format!("create data directory {}", directory.display()))?;
    let probe = directory.join(format!(".self-check-{}.tmp", std::process::id()));
    let result: Result<()> = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe)
            .with_context(|| format!("create writable-data probe {}", probe.display()))?;
        file.write_all(b"openwritr self-check\n")?;
        file.sync_all()?;
        Ok(())
    })();
    let remove_result = std::fs::remove_file(&probe)
        .with_context(|| format!("remove writable-data probe {}", probe.display()));
    result?;
    remove_result?;
    Ok(directory)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writable_data_probe_is_removed() {
        let directory = verify_writable_data_directory().unwrap();
        let prefix = format!(".self-check-{}", std::process::id());
        assert!(!std::fs::read_dir(directory)
            .unwrap()
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().starts_with(&prefix)));
    }
}
