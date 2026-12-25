//! Headless GCG packet capture and decoded JSONL publisher.
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use auto_artifactarium::{ConnectionPacket, GamePacket, GameSniffer, PacketDirection};
use base64::{Engine, prelude::BASE64_STANDARD};
use futures::StreamExt;
use pktmon::filter::{PktMonFilter, TransportProtocol};
use pktmon::{Capture, Packet};
use serde::Serialize;

mod gcg;
pub mod generated {
    include!(concat!(env!("OUT_DIR"), "/gcg_protos/mod.rs"));
}

#[derive(Serialize)]
struct Status<'a> {
    service: &'a str,
    state: &'a str,
    pid: u32,
    packets: u64,
    commands: u64,
    gcg_messages: u64,
    rejected_commands: usize,
    key_exchange: bool,
    output: &'a Path,
    error: Option<String>,
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec(value)?)?;
    if cfg!(windows) && path.exists() {
        let mut target = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(path)?;
        std::io::copy(&mut std::fs::File::open(&tmp)?, &mut target)?;
        std::fs::remove_file(tmp)?;
    } else {
        std::fs::rename(tmp, path)?;
    }
    Ok(())
}

fn load_keys(path: &Path) -> Result<HashMap<u16, Vec<u8>>> {
    let raw: HashMap<u16, String> = serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("read {}", path.display()))?,
    )?;
    raw.into_iter()
        .map(|(version, encoded)| {
            let key = BASE64_STANDARD
                .decode(encoded)
                .context("decode dispatch key")?;
            if key.len() != 4096 {
                bail!("dispatch key {version} must be 4096 bytes");
            }
            Ok((version, key))
        })
        .collect()
}

struct StatusWriter {
    path: PathBuf,
    output: PathBuf,
    packets: u64,
    commands: u64,
    gcg_messages: u64,
}

impl StatusWriter {
    fn publish(&self, state: &str, key: bool, rejected: usize, error: Option<&str>) -> Result<()> {
        write_json(
            &self.path,
            &Status {
                service: "gcg-capture-v1",
                state,
                pid: std::process::id(),
                packets: self.packets,
                commands: self.commands,
                gcg_messages: self.gcg_messages,
                rejected_commands: rejected,
                key_exchange: key,
                output: &self.output,
                error: error.map(str::to_owned),
            },
        )
    }
}

fn failure_status(path: &Path, output: &Path, error: &str) {
    let _ = write_json(
        path,
        &Status {
            service: "gcg-capture-v1",
            state: "failed",
            pid: std::process::id(),
            packets: 0,
            commands: 0,
            gcg_messages: 0,
            rejected_commands: 0,
            key_exchange: false,
            output,
            error: Some(error.to_owned()),
        },
    );
}

async fn run(args: Vec<std::ffi::OsString>) -> Result<()> {
    let mut args = args.into_iter();
    let keys = PathBuf::from(args.next().context("missing keys JSON")?);
    let output = PathBuf::from(args.next().context("missing decoded JSONL output")?);
    let data = output.parent().context("output directory")?;
    std::fs::create_dir_all(data)?;
    let status_path = data.join("capture-status.json");
    let mut writer = StatusWriter {
        path: status_path,
        output: output.clone(),
        packets: 0,
        commands: 0,
        gcg_messages: 0,
    };
    writer.publish("starting", false, 0, None)?;

    let keys = load_keys(&keys)?;
    let mut sniffer = GameSniffer::new().set_initial_keys(keys);
    let mut capture = Capture::new().map_err(|e| anyhow!("pktmon create: {e}"))?;
    for (name, port) in [("GCG UDP 22101", 22101u16), ("GCG UDP 22102", 22102u16)] {
        capture
            .add_filter(PktMonFilter {
                name: name.into(),
                transport_protocol: Some(TransportProtocol::UDP),
                port: port.into(),
                ..Default::default()
            })
            .map_err(|e| anyhow!("pktmon filter: {e}"))?;
    }
    let mut stream = capture
        .stream()
        .map_err(|e| anyhow!("pktmon stream: {e}"))?
        .boxed()
        .fuse();
    let file = OpenOptions::new().create(true).append(true).open(&output)?;
    let mut output_writer = BufWriter::new(file);
    writer.publish("listening", false, 0, None)?;
    eprintln!("gcg-capture-service listening; output={}", output.display());

    let mut report_tick = tokio::time::interval(std::time::Duration::from_secs(1));
    let stop_file = data.join("STOP");
    loop {
        tokio::select! {
            _ = report_tick.tick() => {
                if stop_file.is_file() {
                    let _ = std::fs::remove_file(&stop_file);
                    writer.publish("stopped", sniffer.key_exchange_captured(), sniffer.rejected_commands(), None)?;
                    return Ok(());
                }
                writer.publish("listening", sniffer.key_exchange_captured(), sniffer.rejected_commands(), None)?;
            }
            _ = tokio::signal::ctrl_c() => {
                writer.publish("stopped", sniffer.key_exchange_captured(), sniffer.rejected_commands(), None)?;
                return Ok(());
            }
            packet = stream.next() => {
                let Some(Packet { payload, .. }) = packet else {
                    if stop_file.is_file() {
                        let _ = std::fs::remove_file(&stop_file);
                        writer.publish("stopped", sniffer.key_exchange_captured(), sniffer.rejected_commands(), None)?;
                        return Ok(());
                    }
                    bail!("pktmon stream ended");
                };
                writer.packets += 1;
                match sniffer.receive_packet(payload.to_vec().clone()) {
                    Some(GamePacket::Commands(commands)) => {
                        for command in commands {
                            writer.commands += 1;
                            if command.direction != PacketDirection::Received { continue; }
                            if command.command_id != gcg::ASK_DUEL_RSP && command.command_id != gcg::MESSAGE_PACK_NOTIFY { continue; }
                            if !gcg::response_succeeded(&command.proto_data) { continue; }
                            let Some(message) = gcg::decode_message(command.command_id, &command.proto_data) else { continue; };
                            serde_json::to_writer(&mut output_writer, &message)?;
                            output_writer.write_all(b"\n")?;
                            output_writer.flush()?;
                            writer.gcg_messages += 1;
                        }
                    }
                    Some(GamePacket::Connection(ConnectionPacket::Disconnected { .. })) => {
                        writer.publish("waiting_login", sniffer.key_exchange_captured(), sniffer.rejected_commands(), Some("disconnected; restart the game login"))?;
                    }
                    _ => {}
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let output = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("player-snapshots.jsonl"));
    let status = output
        .parent()
        .unwrap_or(Path::new("."))
        .join("capture-status.json");
    if let Err(error) = run(args).await {
        failure_status(&status, &output, &error.to_string());
        return Err(error);
    }
    Ok(())
}
