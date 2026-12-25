//! Offline decoder for an existing unified Ethernet PCAP. No network listener.
use std::{collections::HashMap, env, fs, path::Path};

use anyhow::{Context, Result, bail};
use auto_artifactarium::{GameCommand, GamePacket, GameSniffer, PacketDirection};
use base64::{Engine, prelude::BASE64_STANDARD};

#[path = "../gcg.rs"]
mod gcg;
pub mod generated {
    include!(concat!(env!("OUT_DIR"), "/gcg_protos/mod.rs"));
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let pcap = args.next().context("missing PCAP path")?;
    let keys = args.next().context("missing fixed dispatch key JSON path")?;
    let output = args.next().context("missing output JSONL path")?;
    let frames = read_pcap_frames(Path::new(&pcap))?;
    let raw: HashMap<u16, String> = serde_json::from_slice(&fs::read(&keys)?)?;
    let keys = raw.into_iter().map(|(version, encoded)| {
        BASE64_STANDARD.decode(encoded).map(|key| (version, key)).context("decode fixed dispatch key")
    }).collect::<Result<HashMap<_, _>>>()?;
    let mut sniffer = GameSniffer::new().set_initial_keys(keys);
    let (mut commands_total, mut gcg_total, mut decoded_total) = (0usize, 0usize, 0usize);
    let mut writer = std::io::BufWriter::new(fs::File::create(&output)?);
    for frame in frames {
        if let Some(GamePacket::Commands(commands)) = sniffer.receive_packet(frame) {
            for command in commands {
                commands_total += 1;
                print_command(&command);
                if command.direction != PacketDirection::Received { continue; }
                if command.command_id != gcg::ASK_DUEL_RSP && command.command_id != gcg::MESSAGE_PACK_NOTIFY { continue; }
                gcg_total += 1;
                if !gcg::response_succeeded(&command.proto_data) { continue; }
                if let Some(message) = gcg::decode_message(command.command_id, &command.proto_data) {
                    serde_json::to_writer(&mut writer, &message)?;
                    use std::io::Write;
                    writer.write_all(b"\n")?;
                    decoded_total += 1;
                }
            }
        }
    }
    println!("commands={commands_total} gcg={gcg_total} decoded={decoded_total} key_exchange={} rejected={}",
        sniffer.key_exchange_captured(), sniffer.rejected_commands());
    if gcg_total == 0 || decoded_total != gcg_total { bail!("not all GCG responses were decoded"); }
    Ok(())
}

fn print_command(command: &GameCommand) {
    println!("command={} direction={} body_len={}", command.command_id,
        match command.direction { PacketDirection::Sent => "sent", PacketDirection::Received => "received" },
        command.proto_data.len());
}

fn read_pcap_frames(path: &Path) -> Result<Vec<Vec<u8>>> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if data.len() < 24 { bail!("PCAP is shorter than its global header"); }
    let little = matches!(&data[0..4], [0xd4, 0xc3, 0xb2, 0xa1] | [0x4d, 0x3c, 0xb2, 0xa1]);
    if !little && !matches!(&data[0..4], [0xa1, 0xb2, 0xc3, 0xd4] | [0xa1, 0xb2, 0x3c, 0x4d]) {
        bail!("unsupported PCAP magic");
    }
    let u32_at = |at: usize| {
        let bytes: [u8; 4] = data[at..at + 4].try_into().expect("four bytes");
        if little { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) }
    };
    if u32_at(20) != 1 { bail!("only Ethernet PCAP link type 1 is supported"); }
    let mut frames = Vec::new();
    let mut at = 24usize;
    while at < data.len() {
        if data.len() - at < 16 { bail!("truncated PCAP record header"); }
        let captured = u32_at(at + 8) as usize;
        at += 16;
        let end = at.checked_add(captured).context("PCAP frame length overflow")?;
        if end > data.len() { bail!("truncated PCAP frame"); }
        frames.push(data[at..end].to_vec());
        at = end;
    }
    Ok(frames)
}
