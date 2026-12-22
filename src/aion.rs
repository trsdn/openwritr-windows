use anyhow::Result;

pub const MODEL_ID: &str = "aion_qnn";

#[derive(Debug, thiserror::Error)]
#[error("The complete transcript and reply budget do not fit the local Aion context")]
pub struct ContextLimit;

#[cfg(all(windows, target_arch = "aarch64"))]
mod npu;

#[cfg(all(windows, target_arch = "aarch64"))]
mod helper {
    use super::*;
    use crate::model_manager::{CancellationToken, ModelManager};
    use anyhow::{anyhow, Context};
    use parking_lot::Mutex;
    use serde::{Deserialize, Serialize};
    use std::io::{BufRead, BufReader, Write};
    use std::os::windows::process::CommandExt;
    use std::process::{Child, ChildStdin, Command, Stdio};
    use std::sync::mpsc::{self, Receiver};
    use std::time::Duration;

    const RESPONSE_PREFIX: &str = "openwritr-aion:";

    #[derive(Serialize, Deserialize)]
    struct Request<S> {
        system: S,
        transcript: S,
    }

    #[derive(Serialize, Deserialize)]
    enum Response {
        Candidate(String),
        ContextLimit,
        Error(String),
    }

    struct Process {
        child: Child,
        stdin: ChildStdin,
        responses: Receiver<serde_json::Result<Response>>,
    }

    impl Process {
        fn spawn() -> Result<Self> {
            let mut child = Command::new(std::env::current_exe()?)
                .arg("--aion-helper")
                .creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .context("start isolated Aion helper")?;
            let stdin = child.stdin.take().context("missing Aion helper stdin")?;
            let stdout = child.stdout.take().context("missing Aion helper stdout")?;
            let (send, responses) = mpsc::channel();
            std::thread::spawn(move || {
                for line in BufReader::new(stdout)
                    .lines()
                    .map_while(std::result::Result::ok)
                {
                    if let Some(payload) = line.strip_prefix(RESPONSE_PREFIX) {
                        if send.send(serde_json::from_str(payload)).is_err() {
                            break;
                        }
                    }
                }
            });
            Ok(Self {
                child,
                stdin,
                responses,
            })
        }

        fn request(&mut self, system: &str, transcript: &str) -> Result<Response> {
            serde_json::to_writer(&mut self.stdin, &Request { system, transcript })
                .context("write Aion helper request")?;
            self.stdin.write_all(b"\n")?;
            self.stdin.flush()?;
            self.responses
                .recv_timeout(Duration::from_secs(120))
                .context("Aion helper stopped or timed out")?
                .context("invalid Aion helper reply")
        }
    }

    impl Drop for Process {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    static PROCESS: Mutex<Option<Process>> = Mutex::new(None);

    pub fn cleanup(system: &str, transcript: &str) -> Result<String> {
        crate::asr::ensure_engine_supported("whisper_npu")
            .context("Local Aion requires supported Snapdragon NPU hardware")?;
        if transcript.len() > crate::cleanup::integrity::MAX_INPUT_CHARS
            || system.len() > crate::cleanup::integrity::MAX_INPUT_CHARS
        {
            return Err(ContextLimit.into());
        }
        let mut process = PROCESS.lock();
        if process.is_none() {
            ModelManager::new()?.ensure(MODEL_ID, &CancellationToken::default(), |_| {})?;
            *process = Some(Process::spawn()?);
        }
        match process
            .as_mut()
            .expect("Aion helper started")
            .request(system, transcript)
        {
            Ok(Response::Candidate(text)) => Ok(text),
            Ok(Response::ContextLimit) => Err(ContextLimit.into()),
            Ok(Response::Error(message)) => Err(anyhow!("Aion inference failed: {message}")),
            Err(error) => {
                *process = None;
                Err(error)
            }
        }
    }

    pub fn run() -> Result<()> {
        let mut output = std::io::stdout().lock();
        let mut runtime = None;
        for line in std::io::stdin().lock().lines() {
            let request: Request<String> =
                serde_json::from_str(&line?).context("invalid Aion helper request")?;
            let result = (|| {
                if runtime.is_none() {
                    let model = ModelManager::verify_cached_archive(MODEL_ID)?;
                    runtime = Some(npu::Runtime::load(&model)?);
                }
                runtime
                    .as_mut()
                    .unwrap()
                    .cleanup(&request.system, &request.transcript)
            })();
            let response = match result {
                Ok(candidate) => Response::Candidate(candidate),
                Err(error) if error.is::<ContextLimit>() => Response::ContextLimit,
                Err(error) => Response::Error(format!("{error:#}")),
            };
            output.write_all(RESPONSE_PREFIX.as_bytes())?;
            serde_json::to_writer(&mut output, &response)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
        Ok(())
    }
}

#[cfg(all(windows, target_arch = "aarch64"))]
pub use helper::{cleanup, run as run_helper};

#[cfg(not(all(windows, target_arch = "aarch64")))]
pub fn cleanup(_system: &str, _transcript: &str) -> Result<String> {
    anyhow::bail!("Local Aion requires Windows ARM64 on Snapdragon X Elite")
}

#[cfg(not(all(windows, target_arch = "aarch64")))]
pub fn run_helper() -> Result<()> {
    anyhow::bail!("Local Aion requires Windows ARM64 on Snapdragon X Elite")
}
