//! Headless GCG packet capture and decoded JSONL publisher.
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use auto_artifactarium::{ConnectionPacket, GamePacket, GameSniffer, PacketDirection};
use base64::{Engine, prelude::BASE64_STANDARD};
use futures::StreamExt;
use pktmon::filter::{PktMonFilter, TransportProtocol};
use pktmon::{Capture, Packet, PacketPayload};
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
    raw_pcap: &'a Path,
    raw_packets: u64,
    raw_skipped: u64,
    error: Option<String>,
}

const PCAP_SNAPLEN: u32 = 65_535;

struct PcapWriter<W: Write> {
    writer: W,
}

impl<W: Write> PcapWriter<W> {
    fn new(mut writer: W) -> Result<Self> {
        let mut header = Vec::with_capacity(24);
        header.extend_from_slice(&0xa1b2c3d4u32.to_le_bytes());
        header.extend_from_slice(&2u16.to_le_bytes());
        header.extend_from_slice(&4u16.to_le_bytes());
        header.extend_from_slice(&0i32.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(&PCAP_SNAPLEN.to_le_bytes());
        header.extend_from_slice(&1u32.to_le_bytes()); // LINKTYPE_ETHERNET
        writer.write_all(&header)?;
        writer.flush()?;
        Ok(Self { writer })
    }

    fn write_record(&mut self, frame: &[u8], seconds: u32, microseconds: u32) -> Result<()> {
        let original_length = u32::try_from(frame.len()).context("packet is too large for PCAP")?;
        let captured_length = original_length.min(PCAP_SNAPLEN);
        let mut header = [0u8; 16];
        header[0..4].copy_from_slice(&seconds.to_le_bytes());
        header[4..8].copy_from_slice(&microseconds.to_le_bytes());
        header[8..12].copy_from_slice(&captured_length.to_le_bytes());
        header[12..16].copy_from_slice(&original_length.to_le_bytes());
        self.writer.write_all(&header)?;
        self.writer.write_all(&frame[..captured_length as usize])?;
        self.writer.flush()?;
        Ok(())
    }

    fn write_now(&mut self, frame: &[u8]) -> Result<()> {
        let elapsed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let seconds = u32::try_from(elapsed.as_secs()).unwrap_or(u32::MAX);
        self.write_record(frame, seconds, elapsed.subsec_micros())
    }
}

fn create_raw_pcap(directory: &Path) -> Result<(PathBuf, File)> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let pid = std::process::id();
    for attempt in 0..1000 {
        let suffix = if attempt == 0 {
            String::new()
        } else {
            format!("-{attempt}")
        };
        let path = directory.join(format!("raw-{seconds}-{pid}{suffix}.pcap"));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error).with_context(|| format!("create {}", path.display())),
        }
    }
    bail!(
        "could not allocate a unique raw PCAP file in {}",
        directory.display()
    )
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
    raw_pcap: PathBuf,
    packets: u64,
    raw_packets: u64,
    raw_skipped: u64,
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
                raw_pcap: &self.raw_pcap,
                raw_packets: self.raw_packets,
                raw_skipped: self.raw_skipped,
                error: error.map(str::to_owned),
            },
        )
    }
}

fn failure_status(path: &Path, output: &Path, error: &str) {
    let mut status = std::fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| {
            serde_json::json!({
                "service": "gcg-capture-v1",
                "packets": 0,
                "commands": 0,
                "gcg_messages": 0,
                "rejected_commands": 0,
                "key_exchange": false,
                "output": output,
            })
        });
    let object = status.as_object_mut().expect("status is an object");
    object.insert("state".into(), "failed".into());
    object.insert("pid".into(), std::process::id().into());
    object.insert("error".into(), error.to_owned().into());
    object
        .entry("raw_pcap")
        .or_insert_with(|| serde_json::Value::Null);
    object.entry("raw_packets").or_insert_with(|| 0.into());
    object.entry("raw_skipped").or_insert_with(|| 0.into());
    let _ = write_json(path, &status);
}

async fn run(args: Vec<std::ffi::OsString>) -> Result<()> {
    let mut args = args.into_iter();
    let keys = PathBuf::from(args.next().context("missing keys JSON")?);
    let output = PathBuf::from(args.next().context("missing decoded JSONL output")?);
    let data = output.parent().context("output directory")?;
    std::fs::create_dir_all(data)?;
    let (raw_path, raw_file) = create_raw_pcap(data)?;
    let mut raw_writer = PcapWriter::new(raw_file)?;
    let status_path = data.join("capture-status.json");
    let mut writer = StatusWriter {
        path: status_path,
        output: output.clone(),
        raw_pcap: raw_path.clone(),
        packets: 0,
        raw_packets: 0,
        raw_skipped: 0,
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
    let mut audit = gcg::SequenceAudit::default();
    let mut output_writer = BufWriter::new(file);
    writer.publish("listening", false, 0, None)?;
    eprintln!(
        "gcg-capture-service listening; output={}; raw_pcap={}",
        output.display(),
        raw_path.display()
    );

    let mut report_tick = tokio::time::interval(std::time::Duration::from_secs(1));
    let stop_file = data.join("STOP");
    loop {
        tokio::select! {
            _ = report_tick.tick() => {
                if stop_file.is_file() {
                    let _ = std::fs::remove_file(&stop_file);
                    writer.publish(
                        "stopped",
                        sniffer.key_exchange_captured(),
                        sniffer.rejected_commands(),
                        sniffer.last_error(),
                    )?;
                    return Ok(());
                }
                writer.publish(
                    "listening",
                    sniffer.key_exchange_captured(),
                    sniffer.rejected_commands(),
                    sniffer.last_error(),
                )?;
            }
            _ = tokio::signal::ctrl_c() => {
                writer.publish(
                    "stopped",
                    sniffer.key_exchange_captured(),
                    sniffer.rejected_commands(),
                    sniffer.last_error(),
                )?;
                return Ok(());
            }
            packet = stream.next() => {
                let Some(Packet { payload, .. }) = packet else {
                    if stop_file.is_file() {
                        let _ = std::fs::remove_file(&stop_file);
                        writer.publish(
                            "stopped",
                            sniffer.key_exchange_captured(),
                            sniffer.rejected_commands(),
                            sniffer.last_error(),
                        )?;
                        return Ok(());
                    }
                    bail!("pktmon stream ended");
                };
                writer.packets += 1;
                match &payload {
                    PacketPayload::Ethernet(frame) => {
                        raw_writer.write_now(frame)?;
                        writer.raw_packets += 1;
                    }
                    _ => writer.raw_skipped += 1,
                }
                match sniffer.receive_packet(payload.to_vec().clone()) {
                    Some(GamePacket::Commands(commands)) => {
                        for command in commands {
                            writer.commands += 1;
                            if command.direction != PacketDirection::Received { continue; }
                            if !gcg::tracked(command.command_id) { continue; }
                            let Some(message) = audit.receive(command.command_id, &command.proto_data) else { continue; };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_standard_ethernet_pcap_and_complete_frame() {
        let mut pcap = PcapWriter::new(Vec::new()).expect("writer");
        let frame = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        pcap.write_record(&frame, 1_700_000_000, 123_456)
            .expect("record");
        let bytes = pcap.writer;

        assert_eq!(&bytes[0..4], &[0xd4, 0xc3, 0xb2, 0xa1]);
        assert_eq!(u16::from_le_bytes(bytes[4..6].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(bytes[6..8].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            65_535
        );
        assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 1);
        assert_eq!(
            u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            1_700_000_000
        );
        assert_eq!(
            u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
            123_456
        );
        assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 10);
        assert_eq!(u32::from_le_bytes(bytes[36..40].try_into().unwrap()), 10);
        assert_eq!(&bytes[40..], &frame);
    }

    #[test]
    fn captures_no_more_than_the_pcap_snaplen() {
        let frame = vec![7u8; PCAP_SNAPLEN as usize + 17];
        let mut pcap = PcapWriter::new(Vec::new()).expect("writer");
        pcap.write_record(&frame, 1, 2).expect("record");
        let bytes = pcap.writer;

        assert_eq!(
            u32::from_le_bytes(bytes[32..36].try_into().unwrap()),
            PCAP_SNAPLEN
        );
        assert_eq!(
            u32::from_le_bytes(bytes[36..40].try_into().unwrap()),
            PCAP_SNAPLEN + 17
        );
        assert_eq!(bytes.len(), 24 + 16 + PCAP_SNAPLEN as usize);
    }
}
