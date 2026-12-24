//! `splash serve`: the model behind an OpenAI-compatible server, started and
//! stopped as LLMBar does with Splash.

mod decoder;
mod options;
mod signals;
mod worker;

use std::error::Error;
use std::sync::Arc;
use std::time::Duration;
use std::{process, thread};

use splash_engine::decode::Sequence;
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_server::{Chat, Config, Log, Server};
use splash_tokenizer::{ChatTemplate, Tokenizer};

use options::ApiKey;
pub use options::Options;
use signals::EndSignals;
use worker::{Inbox, Worker};

use crate::load;

/// How long the running job may take to stop: two steps of a prompt take 6 s,
/// and LLMBar kills the process after 20.
const STOP_PATIENCE: Duration = Duration::from_secs(10);

/// Serves until a signal ends the process; returns only what went wrong
/// before.
pub fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    // First of all, as it holds only for threads started later.
    let signals = EndSignals::hold()?;
    let file = GgufFile::open(&options.model)?;
    let metadata = &file.header().metadata;
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let chat = Chat::new(tokenizer, ChatTemplate::from_metadata(metadata)?);

    let (worker, inbox) = worker::channel(options.context);
    let worker = Arc::new(worker);
    let log = Log::stdout();
    // Before the model is loaded: clients ask whether it is.
    let server = Server::bind(config(options), chat, worker.clone(), log.clone())?;
    let ready = ready_line(options, &server.local_addr().to_string());
    log.line(&format!("Loading · model {}", options.served_name));
    if options.projector {
        log.line("--mmproj is ignored: this server takes no images");
    }
    thread::spawn(move || server.serve());
    let stop_log = log.clone();
    thread::spawn(move || end_when_asked(&signals, &worker, &stop_log));
    work(options, &file, inbox, || log.line(&ready))
}

/// Loads the model, says it is `loaded` and answers jobs with it.
fn work(
    options: &Options,
    file: &GgufFile,
    inbox: Inbox,
    loaded: impl FnOnce(),
) -> Result<(), Box<dyn Error>> {
    let device = Device::new()?;
    let (model, draft) = load::model(&device, file, options.draft.as_deref())?;
    let mut sequence = Sequence::new(&device, &model, options.context)?;
    if let Some(draft) = &draft {
        sequence = sequence.with_draft(draft)?;
    }
    loaded();
    inbox.work(&mut sequence);
    Ok(())
}

fn end_when_asked(signals: &EndSignals, worker: &Worker, log: &Log) -> ! {
    signals.wait();
    log.line("Stopping · releasing engine resources");
    worker.stop(STOP_PATIENCE);
    process::exit(0)
}

fn config(options: &Options) -> Config {
    Config {
        host: options.host.clone(),
        port: options.port,
        api_key: options.api_key.clone().map(|ApiKey(key)| key),
        served_name: options.served_name.clone(),
        allowed_hosts: Vec::new(),
    }
}

fn ready_line(options: &Options, address: &str) -> String {
    let context = match options.context {
        tokens if tokens.is_multiple_of(1024) => format!("{}K", tokens / 1024),
        tokens => tokens.to_string(),
    };
    let name = &options.served_name;
    format!("Ready · {name} · context {context} · text only · http://{address}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ready_line_tells_what_is_served_and_where() {
        let line = |context| {
            let args = ["--model-dir", "m", "--port", "1", "--model", "m6"];
            let context = ["--max-context", context];
            let args = args.iter().chain(&context).map(|arg| (*arg).to_owned());
            ready_line(&Options::parse(args).unwrap(), "127.0.0.1:8081")
        };
        let want = "Ready · m6 · context 128K · text only · http://127.0.0.1:8081";
        assert_eq!(line("131072"), want);
        let want = "Ready · m6 · context 5000 · text only · http://127.0.0.1:8081";
        assert_eq!(line("5000"), want);
    }
}
