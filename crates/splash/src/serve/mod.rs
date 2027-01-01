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
use splash_model::model_file::ModelFile;
use splash_model::target::TargetModel;
use splash_model::vision::VisionTower;
use splash_server::{Chat, ChatFormat, Config, Log, Server};
use splash_tokenizer::{ChatTemplate, Tokenizer};

use options::ApiKey;
pub use options::Options;
use signals::EndSignals;
use worker::{Inbox, Worker};

use crate::load::{self, Family};

#[derive(Clone, Copy)]
struct Files<'a> {
    model: &'a ModelFile,
    /// Of the vision tower, if the model sees pictures.
    projector: Option<&'a GgufFile>,
}

/// How long the running job may take to stop, as LLMBar kills the process after
/// 20 s. It ends between two steps of the GPU, of which a prompt has two under
/// way: 6 s on M6. On Muse Glimmer they may take 40, too long to wait for, and a
/// process that exits still lasts until the parts of a step that the GPU has
/// begun are over, 10 s more: so only an answer being written has the time.
fn stop_patience(format: ChatFormat) -> Duration {
    Duration::from_secs(match format {
        ChatFormat::Qwen4 | ChatFormat::NemoChonk => 10,
        ChatFormat::Glimmer => 1,
    })
}

/// Serves until a signal ends the process; returns only what went wrong
/// before.
pub fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    // First of all, as it holds only for threads started later.
    let signals = EndSignals::hold()?;
    let model = ModelFile::open(&options.model)?;
    let family = Family::of(&model)?;
    let projector = options.projector.as_ref().map(GgufFile::open).transpose();
    let projector = projector.map_err(|err| format!("--mmproj: {err}"))?;
    let files = Files {
        model: &model,
        projector: projector.as_ref(),
    };
    match family {
        Family::Qwen4 => serve(options, signals, files, ChatFormat::Qwen4, load::qwen4),
        Family::Glimmer => serve(options, signals, files, ChatFormat::Glimmer, load::glimmer),
        Family::NemoChonk => serve(
            options,
            signals,
            files,
            ChatFormat::NemoChonk,
            load::nemo_chonk,
        ),
    }
}

/// Listens at once, and answers with the model once `load` has read it.
fn serve<'a, M: TargetModel>(
    options: &Options,
    signals: EndSignals,
    files: Files<'a>,
    format: ChatFormat,
    load: impl FnOnce(&Device, &'a ModelFile, Option<&str>) -> Result<(M, Option<Draft>), ModelError>,
) -> Result<(), Box<dyn Error>> {
    let metadata = files.model.metadata();
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let template = ChatTemplate::from_metadata(metadata)?;
    let mut chat = Chat::new(format, tokenizer, template);
    if files.projector.is_some() {
        chat = chat.with_pictures(options.pictures)?;
    }

    let (worker, inbox) = worker::channel(options.context);
    let worker = Arc::new(worker);
    let log = Log::stdout();
    // Before the model is loaded: clients ask whether it is.
    let server = Server::bind(config(options), chat, worker.clone(), log.clone())?;
    let address = server.local_addr();
    let sees = files.projector.is_some();
    let ready = ready_line(options, sees, &address.to_string());
    log.line(&format!("Loading · model {}", options.served_name));
    if open_to_all(options, address) {
        log.line("Warning · without --api-key whoever reaches this address can use it");
    }
    thread::spawn(move || server.serve());
    let stop_log = log.clone();
    let patience = stop_patience(format);
    thread::spawn(move || end_when_asked(&signals, &worker, patience, &stop_log));
    let loaded = || log.line(&ready);
    work(options, files, load, inbox, loaded)
}

/// Loads the model with `load`, says it is `loaded` and answers jobs with it.
fn work<'a, M: TargetModel>(
    options: &Options,
    files: Files<'a>,
    load: impl FnOnce(&Device, &'a ModelFile, Option<&str>) -> Result<(M, Option<Draft>), ModelError>,
    inbox: Inbox,
    loaded: impl FnOnce(),
) -> Result<(), Box<dyn Error>> {
    let (context, most) = (options.context, M::MOST_TOKENS);
    if context > most {
        return Err(format!("--max-context {context} exceeds {most}").into());
    }
    let device = Device::new()?;
    let (model, draft) = load(&device, files.model, options.draft.as_deref())?;
    let tower = files.projector.map(|file| VisionTower::load(&device, file));
    let tower = tower.transpose()?;
    if let Some(tower) = &tower {
        check_width(tower.output(), model.sizes().hidden)?;
    }
    let mut sequence = Sequence::new(&device, &model, context)?;
    if let Some(draft) = &draft {
        sequence = sequence.with_draft(draft)?;
    }
    if let Some(tower) = &tower {
        sequence = sequence.with_encoder(tower);
    }
    decoder::warm_up(&mut sequence, tower.as_ref())?;
    loaded();
    inbox.work(&mut sequence);
    Ok(())
}

/// Refuses a projector of another model, whose rows are not as wide.
fn check_width(projector: u32, model: u32) -> Result<(), String> {
    if projector == model {
        return Ok(());
    }
    Err(format!(
        "--mmproj: the projector is of another model: its rows have {projector} values, the \
         model's {model}"
    ))
}

fn end_when_asked(signals: &EndSignals, worker: &Worker, patience: Duration, log: &Log) -> ! {
    signals.wait();
    log.line("Stopping · releasing engine resources");
    worker.stop(patience);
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

/// As upstream's, which names what a server is without: whether it `sees`.
fn ready_line(options: &Options, sees: bool, address: &str) -> String {
    let context = match options.context {
        tokens if tokens.is_multiple_of(1024) => format!("{}K", tokens / 1024),
        tokens => tokens.to_string(),
    };
    let name = &options.served_name;
    let without = if sees { "" } else { " · text only" };
    format!("Ready · {name} · context {context}{without} · http://{address}")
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
    fn a_projector_of_another_model_is_refused() {
        assert!(check_width(2048, 2048).is_ok());
        let refused = check_width(6144, 2048).unwrap_err();
        assert!(refused.starts_with("--mmproj: the projector is of another model"));
    }

    #[test]
    fn the_ready_line_tells_what_is_served_and_where() {
        let line = |context, sees| {
            let args = ["--model-dir", "m", "--port", "1", "--model", "m6"];
            let context = ["--max-context", context];
            let args = args.iter().chain(&context).map(|arg| (*arg).to_owned());
            ready_line(&Options::parse(args).unwrap(), sees, "127.0.0.1:8081")
        };
        let want = "Ready · m6 · context 128K · text only · http://127.0.0.1:8081";
        assert_eq!(line("131072", false), want);
        let want = "Ready · m6 · context 128K · http://127.0.0.1:8081";
        assert_eq!(line("131072", true), want);
        let want = "Ready · m6 · context 5000 · text only · http://127.0.0.1:8081";
        assert_eq!(line("5000", false), want);
    }
}
