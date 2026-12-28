//! `splash serve`: the model behind an OpenAI-compatible server, started and
//! stopped as LLMBar does with Splash.

mod decoder;
mod options;
mod signals;
mod worker;

use std::error::Error;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use std::{process, thread};

use splash_engine::decode::Sequence;
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::ModelError;
use splash_model::draft::Draft;
use splash_model::target::TargetModel;
use splash_server::{Chat, ChatFormat, Config, Log, Server};
use splash_tokenizer::{ChatTemplate, Tokenizer};

use options::ApiKey;
pub use options::Options;
use signals::EndSignals;
use worker::{Inbox, Worker};

use crate::load::{self, Family};

/// How long the running job may take to stop: two steps of a prompt take 6 s,
/// and LLMBar kills the process after 20.
const STOP_PATIENCE: Duration = Duration::from_secs(10);

/// Serves until a signal ends the process; returns only what went wrong
/// before.
pub fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    // First of all, as it holds only for threads started later.
    let signals = EndSignals::hold()?;
    let file = GgufFile::open(&options.model)?;
    let load = match Family::of(&file)? {
        Family::Qwen4 => load::qwen4,
        Family::Glimmer => {
            return Err("serve does not run Muse Glimmer yet, only generate does".into());
        }
    };
    let metadata = &file.header().metadata;
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let template = ChatTemplate::from_metadata(metadata)?;
    let chat = Chat::new(ChatFormat::Qwen4, tokenizer, template);

    let (worker, inbox) = worker::channel(options.context);
    let worker = Arc::new(worker);
    let log = Log::stdout();
    // Before the model is loaded: clients ask whether it is.
    let server = Server::bind(config(options), chat, worker.clone(), log.clone())?;
    let address = server.local_addr();
    let ready = ready_line(options, &address.to_string());
    log.line(&format!("Loading · model {}", options.served_name));
    if options.projector {
        log.line("--mmproj is ignored: this server takes no images");
    }
    if open_to_all(options, address) {
        log.line("Warning · without --api-key whoever reaches this address can use it");
    }
    thread::spawn(move || server.serve());
    let stop_log = log.clone();
    thread::spawn(move || end_when_asked(&signals, &worker, &stop_log));
    let loaded = || log.line(&ready);
    work(options, &file, load, inbox, loaded)
}

/// Loads the model with `load`, says it is `loaded` and answers jobs with it.
fn work<'a, M: TargetModel>(
    options: &Options,
    file: &'a GgufFile,
    load: impl FnOnce(&Device, &'a GgufFile, Option<&str>) -> Result<(M, Option<Draft>), ModelError>,
    inbox: Inbox,
    loaded: impl FnOnce(),
) -> Result<(), Box<dyn Error>> {
    let (context, most) = (options.context, M::MOST_TOKENS);
    if context > most {
        return Err(format!("--max-context {context} exceeds {most}").into());
    }
    let device = Device::new()?;
    let (model, draft) = load(&device, file, options.draft.as_deref())?;
    let mut sequence = Sequence::new(&device, &model, context)?;
    if let Some(draft) = &draft {
        sequence = sequence.with_draft(draft)?;
    }
    decoder::warm_up(&mut sequence)?;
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

/// Whether other machines may reach the server and need no key.
fn open_to_all(options: &Options, address: SocketAddr) -> bool {
    options.api_key.is_none() && !address.ip().is_loopback()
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
    fn a_server_is_open_to_all_only_beyond_this_machine_and_without_a_key() {
        let open = |address: &str, key: &[&str]| {
            let args = ["--model-dir", "m", "--port", "1", "--model", "m6"];
            let args = args.iter().chain(key).map(|arg| (*arg).to_owned());
            open_to_all(&Options::parse(args).unwrap(), address.parse().unwrap())
        };
        assert!(open("0.0.0.0:1", &[]));
        assert!(open("[::]:1", &[]));
        assert!(!open("0.0.0.0:1", &["--api-key", "k"]));
        assert!(!open("127.0.0.1:1", &[]));
        assert!(!open("[::1]:1", &[]));
    }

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
