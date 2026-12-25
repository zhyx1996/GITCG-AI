//! Decoded Genshin TCG messages for the player-visible AI input pipeline.
use protobuf::{Enum, EnumOrUnknown, Message, UnknownValueRef};
use serde_json::{Map, Value, json};

use generated::cmd_gcg_live as pb;

pub const ASK_DUEL_RSP: u16 = 21064;
pub const MESSAGE_PACK_NOTIFY: u16 = 1527;
const RETCODE: u32 = 3;

fn unknown_value(value: UnknownValueRef<'_>) -> Value {
    match value {
        UnknownValueRef::Fixed32(value) => Value::from(value),
        UnknownValueRef::Fixed64(value) => Value::from(value),
        UnknownValueRef::Varint(value) => Value::from(value),
        UnknownValueRef::LengthDelimited(value) => Value::from(
            value
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
        ),
    }
}

fn insert_unknowns<T: Message>(message: &T, fields: &mut Map<String, Value>) {
    for (number, field) in message.special_fields().unknown_fields().iter() {
        fields.insert(number.to_string(), unknown_value(field));
    }
}

fn enum_value<T: Enum>(value: &EnumOrUnknown<T>) -> Value {
    Value::from(value.value())
}

fn gcg_token(token: &pb::GCGToken) -> Value {
    json!({"key": token.key, "value": token.value})
}

fn gcg_card(card: &pb::GCGCard) -> Value {
    let mut fields = Map::new();
    fields.insert("guid".into(), Value::from(card.guid));
    fields.insert("id".into(), Value::from(card.id));
    fields.insert("controller_id".into(), Value::from(card.controller_id));
    fields.insert("face_type".into(), Value::from(card.face_type));
    fields.insert("is_show".into(), Value::from(card.is_show));
    fields.insert("skill_id_list".into(), json!(card.skill_id_list));
    fields.insert("tag_list".into(), json!(card.tag_list));
    fields.insert(
        "token_list".into(),
        Value::Array(card.token_list.iter().map(gcg_token).collect()),
    );
    insert_unknowns(card, &mut fields);
    Value::Object(fields)
}

fn gcg_zone(zone: &pb::GCGZone) -> Value {
    let mut fields = Map::new();
    fields.insert("card_list".into(), json!(zone.card_list));
    insert_unknowns(zone, &mut fields);
    Value::Object(fields)
}

fn uint32_pairs(pairs: &[full::Uint32Pair]) -> Value {
    Value::Array(
        pairs
            .iter()
            .map(|pair| json!({"key": pair.key, "value": pair.value}))
            .collect(),
    )
}

fn insert_optional_zone(fields: &mut Map<String, Value>, name: &str, zone: &protobuf::MessageField<pb::GCGZone>) {
    if let Some(zone) = zone.as_ref() {
        fields.insert(name.into(), gcg_zone(zone));
    }
}

fn gcg_field(field: &pb::GCGPlayerField) -> Value {
    let mut fields = Map::new();
    fields.insert("controller_id".into(), Value::from(field.controller_id));
    fields.insert("deck_card_num".into(), Value::from(field.deck_card_num));
    fields.insert("dice_count".into(), Value::from(field.OILJKBCFNMB));
    fields.insert(
        "on_stage_character_guid".into(),
        Value::from(field.OALBIACICOG),
    );
    fields.insert("field_show_id".into(), Value::from(field.LDEAILBPGPO));
    fields.insert("is_passed".into(), Value::from(field.is_passed));
    fields.insert(
        "dice_side_list".into(),
        Value::Array(field.dice_side_list.iter().map(enum_value).collect()),
    );
    // Keep both wire names and the meanings recovered from the 7.3 sample.
    // Never turn an absent zone into an empty zone: FieldUpdate is selective.
    for (wire, semantic, zone) in [
        ("DPDKMLHALOI", "character_zone", &field.DPDKMLHALOI),
        ("BENLPCKCKLL", "hand_zone", &field.BENLPCKCKLL),
        ("BMOKPICFFJK", "summon_zone", &field.BMOKPICFFJK),
        ("EGFAAHDKNND", "assist_zone", &field.EGFAAHDKNND),
        ("EBCPLLCEDJB", "on_stage_zone", &field.EBCPLLCEDJB),
    ] {
        insert_optional_zone(&mut fields, wire, zone);
        insert_optional_zone(&mut fields, semantic, zone);
    }
    fields.insert(
        "modify_zone_map".into(),
        Value::Object(
            field
                .modify_zone_map
                .iter()
                .map(|(owner, zone)| (owner.to_string(), gcg_zone(zone)))
                .collect(),
        ),
    );
    insert_unknowns(field, &mut fields);
    Value::Object(fields)
}

fn gcg_phase(phase: &pb::GCGPhase) -> Value {
    let mut fields = Map::new();
    fields.insert("phase_type".into(), enum_value(&phase.phase_type));
    insert_unknowns(phase, &mut fields);
    Value::Object(fields)
}

fn gcg_duel(duel: &pb::GCGDuel) -> Value {
    let mut fields = Map::new();
    fields.insert("controller_id".into(), Value::from(duel.controller_id));
    fields.insert("round".into(), Value::from(duel.round));
    fields.insert("server_seq".into(), Value::from(duel.server_seq));
    fields.insert("card_id_list".into(), json!(duel.card_id_list));
    fields.insert(
        "field_list".into(),
        Value::Array(duel.field_list.iter().map(gcg_field).collect()),
    );
    fields.insert(
        "card_list".into(),
        Value::Array(duel.card_list.iter().map(gcg_card).collect()),
    );
    if let Some(phase) = duel.phase.as_ref() {
        fields.insert("phase".into(), gcg_phase(phase));
    }
    insert_unknowns(duel, &mut fields);
    Value::Object(fields)
}

pub fn decode_message(command_id: u16, bytes: &[u8]) -> Option<Value> {
    match command_id {
        ASK_DUEL_RSP => {
            let response = pb::GCGAskDuelRsp::parse_from_bytes(bytes).ok()?;
            let duel = response.duel.as_ref()?;
            if response.retcode != 0 {
                return None;
            }
            Some(json!({"retcode": response.retcode, "duel": gcg_duel(duel)}))
        }
        MESSAGE_PACK_NOTIFY => decode_message_pack(bytes),
        _ => None,
    }
}

fn gcg_damage_detail(detail: &full::GCGDamageDetail) -> Value {
    json!({"skill_id": detail.skill_id, "card_guid": detail.card_guid})
}

fn discover_json(discover: &full::Discover) -> Value {
    json!({"guid_list":discover.guid_list,"is_can_refresh":discover.is_can_refresh,"is_continue":discover.is_continue,"extra_info":discover.extra_info,"IMIMAKDGPAJ":discover.IMIMAKDGPAJ,"DJHBHDJJOCH":discover.DJHBHDJJOCH})
}

fn decode_message_pack(bytes: &[u8]) -> Option<Value> {
    let packet = full::GCGMessagePackNotify::parse_from_bytes(bytes).ok()?;
    let packs = packet
        .msg_pack_list
        .iter()
        .map(|pack| {
            let messages = pack.msg_list.iter().map(message_json).collect::<Vec<_>>();
            json!({
                "controller_id": pack.controller_id,
                "action_type": enum_value(&pack.action_type),
                "action_trans_id": pack.action_trans_id,
                "messages": messages,
            })
        })
        .collect::<Vec<_>>();
    Some(
        json!({"schema":"gcg-message-pack-v1", "server_seq": packet.server_seq, "msg_pack_list": packs}),
    )
}

fn message_json(message: &full::GCGMessage) -> Value {
    use full::gcgmessage::Message as M;
    let Some(ref value) = message.message else {
        return json!({"type":"unknown"});
    };
    match value {
        M::TokenChange(v) => {
            json!({"type":"token_change","card_guid":v.card_guid,"token_type":v.token_type,"before_raw":v.NJHMFHEFILJ,"after_raw":v.GKMHBDGJLOA,"reason":enum_value(&v.reason)})
        }
        M::PhaseChange(v) => {
            let detail = v.detail.as_ref().and_then(|detail| detail.detail.as_ref()).map(|d| {
                use full::gcgphase_detail::Detail;
                match d { Detail::Discover(discover) => json!({"discover":discover_json(discover)}) }
            });
            json!({"type":"phase_change","before":enum_value(&v.before_phase),"after":enum_value(&v.after_phase),"allow_controller_list":uint32_pairs(&v.allow_controller_list),"detail":detail})
        }
        M::AddCards(v) => {
            json!({"type":"add_cards","controller_id":v.controller_id,"zone":v.zone,"guids":v.card_guid_list})
        }
        M::RemoveCards(v) => {
            json!({"type":"remove_cards","controller_id":v.controller_id,"zone":v.zone,"guids":v.card_guid_list})
        }
        M::SelectOnStage(v) => {
            json!({"type":"select_on_stage","controller_id":v.controller_id,"card_guid":v.card_guid})
        }
        M::DiceRoll(v) => {
            json!({"type":"dice_roll","controller_id":v.controller_id,"dice_num":v.dice_num,"dice":v.dice_side_list.iter().map(enum_value).collect::<Vec<_>>()})
        }
        M::DiceReroll(v) => {
            json!({"type":"dice_reroll","controller_id":v.controller_id,"selected":v.select_dice_index_list,"dice":v.dice_side_list.iter().map(enum_value).collect::<Vec<_>>()})
        }
        M::Pass(v) => json!({"type":"pass","controller_id":v.controller_id}),
        M::CharDie(v) => {
            json!({"type":"char_die","controller_id":v.controller_id,"card_guid":v.card_guid})
        }
        M::SkillResult(v) => {
            json!({"type":"skill_result","detail_list":v.detail_list.iter().map(gcg_damage_detail).collect::<Vec<_>>(),"skill_id":v.skill_id,"before_hp":v.before_hp,"damage":v.damage,"AFCDNCAJJKH":v.AFCDNCAJJKH,"DLEOEBFBEDC":v.DLEOEBFBEDC,"CBAFODNNGKH":v.CBAFODNNGKH,"IPAGJBNKMNF":v.IPAGJBNKMNF,"NILHNGHDMFL":v.NILHNGHDMFL,"CPNHLODLIFL":v.CPNHLODLIFL,"IPLMBFFEOBM":v.IPLMBFFEOBM})
        }
        M::NoDamageSkillResult(v) => {
            json!({"type":"no_damage_skill_result","detail_list":v.detail_list.iter().map(gcg_damage_detail).collect::<Vec<_>>(),"CBAFODNNGKH":v.CBAFODNNGKH,"AFCDNCAJJKH":v.AFCDNCAJJKH,"CPNHLODLIFL":v.CPNHLODLIFL,"skill_id":v.skill_id,"IPLMBFFEOBM":v.IPLMBFFEOBM,"DLEOEBFBEDC":v.DLEOEBFBEDC})
        }
        M::CostDice(v) => {
            json!({"type":"cost_dice","controller_id":v.controller_id,"selected":v.select_dice_index_list})
        }
        M::AddDice(v) => {
            json!({
                "type":"add_dice",
                "controller_id":v.controller_id,
                "reason":enum_value(&v.reason),
                "change_count":v.change_count,
                "before_dice_map":v.before_dice_map.iter().map(|(slot, face)| (slot.to_string(), enum_value(face))).collect::<Map<String, Value>>(),
                "dice_map":v.dice_map.iter().map(|(slot, face)| (slot.to_string(), enum_value(face))).collect::<Map<String, Value>>()
            })
        }
        M::MoveCard(v) => {
            json!({"type":"move_card","controller_id":v.controller_id,"guids":v.card_guid_list,"from":v.from_zone,"to":v.to_zone})
        }
        M::UseSkill(v) => json!({"type":"use_skill","skill_id":v.skill_id,"card_guid":v.card_guid}),
        M::NewCard(v) => json!({"type":"new_card","card":v.card.as_ref().map(gcg_card)}),
        M::UpdateController(v) => {
            json!({"type":"update_controller","allow_controller_list":uint32_pairs(&v.allow_controller_list)})
        }
        M::ModifyAdd(v) => json!({
            "type":"modify_add",
            "card_guid_list":v.card_guid_list,
            "controller_id":v.controller_id,
            "owner_card_guid":v.owner_card_guid,
            "pos":v.pos,
            "reason":enum_value(&v.reason)
        }),
        M::ModifyRemove(v) => json!({
            "type":"modify_remove",
            "card_guid_list":v.card_guid_list,
            "controller_id":v.controller_id,
            "owner_card_guid":v.owner_card_guid,
            "reason":enum_value(&v.reason)
        }),
        M::UseSkillEnd(v) => json!({"type":"use_skill_end","skill_id":v.skill_id}),
        M::DuelDataChange(v) => json!({"type":"duel_data_change","round":v.round}),
        M::ClientPerform(v) => json!({"type":"client_perform","perform_type":v.perform_type}),
        M::GameOver(v) => {
            json!({"type":"game_over","winner":v.win_controller_id,"reason":enum_value(&v.end_reason)})
        }
        M::OpTimer(v) => json!({"type":"op_timer","controller_id":v.controller_id}),
        M::WaitingListChange(v) => {
            json!({"type":"waiting_list_change","controller_id":v.controller_id,"index":v.cur_index})
        }
        M::CardUpdate(v) => json!({"type":"card_update","card":v.card.as_ref().map(gcg_card)}),
        M::CostRevise(_) => json!({"type":"cost_revise"}),
        M::PhaseContinue(_) => json!({"type":"phase_continue"}),
        M::ReactionBegin(v) => {
            json!({"type":"reaction_begin","card_guid":v.card_guid,"skill_id":v.skill_id})
        }
        M::ReactionEnd(v) => json!({"type":"reaction_end","skill_id":v.skill_id}),
        M::UseLegend(v) => json!({"type":"use_legend","controller_id":v.controller_id,"card_guid":v.card_guid,"PNDDMELCMDD":v.PNDDMELCMDD}),
        M::CardHenshin(v) => json!({"type":"card_henshin","card":v.card.as_ref().map(gcg_card)}),
        M::ZoneShuffle(v) => json!({"type":"zone_shuffle","controller_id":v.controller_id}),
        M::TransferCardToOpponent(v) => json!({"type":"transfer_card","card_guid":v.card_guid}),
        M::DiscoverEnd(_) => json!({"type":"discover_end"}),
        M::BustCards(v) => json!({"type":"bust_cards","guids":v.card_guid_list}),
        M::ChangeCharacterIndex(v) => {
            json!({"type":"change_character_index","controller_id":v.controller_id,"indices":v.new_character_index_list})
        }
        M::FieldUpdate(v) => {
            let mut fields = Map::new();
            fields.insert("type".into(), "field_update".into());
            fields.insert("controller_id".into(), Value::from(v.controller_id));
            fields.insert("cards".into(), Value::Array(v.card_list.iter().map(gcg_card).collect()));
            for (wire, semantic, zone) in [
                ("DPDKMLHALOI", "character_zone", &v.DPDKMLHALOI),
                ("BENLPCKCKLL", "hand_zone", &v.BENLPCKCKLL),
                ("BMOKPICFFJK", "summon_zone", &v.BMOKPICFFJK),
                ("EGFAAHDKNND", "assist_zone", &v.EGFAAHDKNND),
                ("EBCPLLCEDJB", "on_stage_zone", &v.EBCPLLCEDJB),
            ] {
                insert_optional_zone(&mut fields, wire, zone);
                insert_optional_zone(&mut fields, semantic, zone);
            }
            fields.insert("modify_zone_map".into(), Value::Object(v.modify_zone_map.iter().map(|(owner, zone)| (owner.to_string(), gcg_zone(zone))).collect()));
            fields.insert("deck_card_num".into(), Value::from(v.deck_card_num));
            Value::Object(fields)
        }
        M::ElementMasteryChange(v) => {
            json!({"type":"element_mastery_change","controller_id":v.controller_id,"value":v.value})
        }
        M::DiscoverRefreshCount(v) => {
            json!({"type":"discover_refresh_count","controller_id":v.controller_id})
        }
        M::DiscoverRefresh(v) => {
            json!({"type":"discover_refresh","controller_id":v.controller_id,"guids":v.guid_list})
        }
        M::BreakUp(v) => json!({"type":"break_up","card":v.card.as_ref().map(gcg_card)}),
        M::ReplaceChar(v) => {
            json!({"type":"replace_char","old_guid":v.old_guid,"new_guid":v.new_guid})
        }
        M::AddAttachmentCard(v) => {
            json!({"type":"add_attachment_card","controller_id":v.controller_id,"card_id":v.card_id,"zone":v.zone_type})
        }
        M::GlobalVariableChange(_) => json!({"type":"global_variable_change"}),
    }
}

fn decode_wire_field(tag: u64, wire: u8, bytes: &[u8], offset: &mut usize) -> Option<u64> {
    let number = tag >> 3;
    match wire {
        0 => {
            let mut value = 0u64;
            for shift in (0..64).step_by(7) {
                let byte = *bytes.get(*offset)?;
                *offset += 1;
                value |= u64::from(byte & 0x7f) << shift;
                if byte & 0x80 == 0 {
                    return if number == u64::from(RETCODE) {
                        Some(value)
                    } else {
                        Some(0)
                    };
                }
            }
            return None;
        }
        1 => *offset = offset.checked_add(8)?,
        2 => {
            let mut length = 0usize;
            let mut complete = false;
            for shift in (0..64).step_by(7) {
                let byte = *bytes.get(*offset)?;
                *offset += 1;
                length |= usize::from(byte & 0x7f) << shift;
                if byte & 0x80 == 0 {
                    complete = true;
                    break;
                }
            }
            if !complete || offset.checked_add(length)? > bytes.len() {
                return None;
            }
            *offset += length;
        }
        5 => *offset = offset.checked_add(4)?,
        _ => return None,
    }
    (*offset <= bytes.len()).then_some(0)
}

pub fn response_succeeded(bytes: &[u8]) -> bool {
    let mut offset = 0;
    while offset < bytes.len() {
        let Some(tag) = read_varint(bytes, &mut offset) else {
            return false;
        };
        if tag >> 3 == 0 {
            return false;
        }
        let wire = (tag & 7) as u8;
        let Some(retcode) = decode_wire_field(tag, wire, bytes, &mut offset) else {
            return false;
        };
        if tag >> 3 == u64::from(RETCODE) && retcode != 0 {
            return false;
        }
    }
    true
}

fn read_varint(bytes: &[u8], offset: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*offset)?;
        *offset += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

pub mod generated {
    include!(concat!(env!("OUT_DIR"), "/gcg_protos/mod.rs"));
}

use generated::cmd_gcg_pack as full;

#[cfg(test)]
mod tests {
    use super::*;
    use pb::{
        GCGAskDuelRsp, GCGCard, GCGDiceSideType, GCGDuel, GCGPhase, GCGPhaseType, GCGPlayerField,
        GCGZone,
    };

    fn zone(cards: &[u32]) -> GCGZone {
        GCGZone { card_list: cards.to_vec(), ..Default::default() }
    }

    fn notify(message: full::gcgmessage::Message) -> Value {
        let packet = full::GCGMessagePackNotify {
            server_seq: 17,
            msg_pack_list: vec![full::GCGMessagePack {
                controller_id: 2,
                msg_list: vec![full::GCGMessage { message: Some(message), ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        };
        decode_message_pack(&packet.write_to_bytes().unwrap()).unwrap()
    }

    #[test]
    fn decodes_player_visible_duel() {
        let first = GCGPlayerField {
            controller_id: 1,
            deck_card_num: 20,
            dice_side_list: vec![EnumOrUnknown::new(GCGDiceSideType::GCG_DICE_SIDE_TYPE_PAIMON)],
            DPDKMLHALOI: Some(zone(&[6])).into(),
            BMOKPICFFJK: Some(zone(&[4])).into(),
            ..Default::default()
        };
        let second = GCGPlayerField {
            controller_id: 2,
            deck_card_num: 19,
            DPDKMLHALOI: Some(zone(&[5])).into(),
            BMOKPICFFJK: Some(zone(&[3])).into(),
            is_passed: true,
            BENLPCKCKLL: Some(zone(&[5])).into(),
            ..Default::default()
        };
        let duel = GCGDuel {
            controller_id: 1,
            round: 3,
            phase: Some(GCGPhase {
                phase_type: EnumOrUnknown::new(GCGPhaseType::GCG_PHASE_TYPE_MAIN),
                ..Default::default()
            }).into(),
            field_list: vec![first, second],
            card_list: vec![
                GCGCard { guid: 3, id: 3001, controller_id: 1, is_show: true, ..Default::default() },
                GCGCard { guid: 6, id: 0, controller_id: 1, is_show: false, ..Default::default() },
            ],
            ..Default::default()
        };
        let response = GCGAskDuelRsp { retcode: 0, duel: Some(duel).into(), ..Default::default() };
        let bytes = response.write_to_bytes().unwrap();
        let decoded = decode_message(ASK_DUEL_RSP, &bytes).unwrap();
        assert_eq!(decoded["duel"]["controller_id"], 1);
        assert_eq!(decoded["duel"]["round"], 3);
        assert_eq!(decoded["duel"]["field_list"][1]["is_passed"], true);
        assert_eq!(decoded["duel"]["field_list"][0]["DPDKMLHALOI"]["card_list"], json!([6]));
        assert_eq!(decoded["duel"]["field_list"][1]["BENLPCKCKLL"]["card_list"], json!([5]));
        assert_eq!(decoded["duel"]["field_list"][0]["character_zone"]["card_list"], json!([6]));
        assert_eq!(decoded["duel"]["field_list"][1]["hand_zone"]["card_list"], json!([5]));
        assert!(decoded["duel"]["field_list"][1].get("BMOKPICFFJK").is_some());
        assert!(decoded["duel"]["field_list"][1].get("EGFAAHDKNND").is_none());
        assert_eq!(decoded["duel"]["card_list"][1]["id"], 0);
        assert_eq!(decoded["duel"]["card_list"][1]["is_show"], false);
        assert!(response_succeeded(&bytes));
    }

    #[test]
    fn phase_change_emits_allow_list_and_discover() {
        let out = notify(full::gcgmessage::Message::PhaseChange(full::GCGMsgPhaseChange {
            allow_controller_list: vec![full::Uint32Pair { key: 1, value: 1, ..Default::default() }, full::Uint32Pair { key: 2, value: 0, ..Default::default() }],
            before_phase: EnumOrUnknown::new(pb::GCGPhaseType::GCG_PHASE_TYPE_MAIN),
            after_phase: EnumOrUnknown::new(pb::GCGPhaseType::GCG_PHASE_TYPE_DISCOVER),
            detail: Some(full::GCGPhaseDetail {
                detail: Some(full::gcgphase_detail::Detail::Discover(full::Discover {
                    guid_list: vec![7, 9], is_can_refresh: true, is_continue: false, extra_info: 4,
                    IMIMAKDGPAJ: 11, DJHBHDJJOCH: 12, ..Default::default()
                })),
                ..Default::default()
            }).into(),
            ..Default::default()
        }));
        let m = &out["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["allow_controller_list"], json!([{"key":1,"value":1},{"key":2,"value":0}]));
        assert_eq!(m["detail"]["discover"]["guid_list"], json!([7, 9]));
        assert_eq!(m["detail"]["discover"]["is_can_refresh"], true);
        assert_eq!(m["detail"]["discover"]["DJHBHDJJOCH"], 12);
    }

    #[test]
    fn controller_modify_and_legend_preserve_wire_fields() {
        let m = &notify(full::gcgmessage::Message::UpdateController(full::GCGMsgUpdateController {
            allow_controller_list: vec![full::Uint32Pair { key: 2, value: 1, ..Default::default() }], ..Default::default()
        }))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["allow_controller_list"], json!([{"key":2,"value":1}]));
        assert!(m.get("controller_id").is_none());
        let m = &notify(full::gcgmessage::Message::ModifyAdd(full::GCGMsgModifyAdd {
            card_guid_list: vec![41, 42], controller_id: 1, reason: EnumOrUnknown::new(full::GCGReason::REASON_NONE),
            owner_card_guid: 7, pos: 2, ..Default::default()
        }))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["card_guid_list"], json!([41, 42]));
        assert_eq!(m["owner_card_guid"], 7);
        assert_eq!(m["pos"], 2);
        let m = &notify(full::gcgmessage::Message::ModifyRemove(full::GCGMsgModifyRemove {
            card_guid_list: vec![41], controller_id: 1, owner_card_guid: 7,
            reason: EnumOrUnknown::new(full::GCGReason::REASON_NONE), ..Default::default()
        }))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["card_guid_list"], json!([41]));
        let m = &notify(full::gcgmessage::Message::UseLegend(full::GCGMsgUseLegend {
            card_guid: 0, controller_id: 1, PNDDMELCMDD: false, ..Default::default()
        }))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["PNDDMELCMDD"], false);
        assert!(m.get("flag").is_none());
    }

    #[test]
    fn dice_skill_token_and_field_updates_keep_lossless_fields() {
        let add = full::GCGMsgAddDice {
            before_dice_map: [(3, EnumOrUnknown::new(pb::GCGDiceSideType::GCG_DICE_SIDE_TYPE_PYRO))].into_iter().collect(),
            dice_map: [(3, EnumOrUnknown::new(pb::GCGDiceSideType::GCG_DICE_SIDE_TYPE_PAIMON))].into_iter().collect(),
            controller_id: 1, reason: EnumOrUnknown::new(full::GCGReason::REASON_NONE), change_count: 1, ..Default::default()
        };
        let m = &notify(full::gcgmessage::Message::AddDice(add))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["before_dice_map"]["3"], 3);
        assert_eq!(m["dice_map"]["3"], 8);
        let skill = full::GCGMsgSkillResult {
            skill_id: 11152, before_hp: 10, damage: 1, AFCDNCAJJKH: 34, DLEOEBFBEDC: 11,
            CBAFODNNGKH: 14, IPAGJBNKMNF: 15, NILHNGHDMFL: 5, CPNHLODLIFL: 12, IPLMBFFEOBM: 3,
            detail_list: vec![full::GCGDamageDetail { skill_id: 11152, card_guid: 34, ..Default::default() }], ..Default::default()
        };
        let m = &notify(full::gcgmessage::Message::SkillResult(skill))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["AFCDNCAJJKH"], 34);
        assert_eq!(m["detail_list"][0], json!({"skill_id":11152,"card_guid":34}));
        let m = &notify(full::gcgmessage::Message::NoDamageSkillResult(full::GCGMsgNoDamageSkillResult {
            skill_id: 106, CBAFODNNGKH: 9, AFCDNCAJJKH: 15, CPNHLODLIFL: 13, IPLMBFFEOBM: 11, DLEOEBFBEDC: 3,
            ..Default::default()
        }))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["type"], "no_damage_skill_result");
        assert_eq!(m["CBAFODNNGKH"], 9);
        let m = &notify(full::gcgmessage::Message::TokenChange(full::GCGMsgTokenChange {
            card_guid: 34, token_type: 1, NJHMFHEFILJ: 9, GKMHBDGJLOA: 10,
            reason: EnumOrUnknown::new(full::GCGReason::REASON_NONE), ..Default::default()
        }))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["before_raw"], 9);
        assert_eq!(m["after_raw"], 10);
        assert!(m.get("value").is_none());
        let update = full::GCGMsgFieldUpdate {
            controller_id: 1, deck_card_num: 23,
            DPDKMLHALOI: Some(zone(&[1, 2])).into(), BENLPCKCKLL: Some(zone(&[])).into(),
            ..Default::default()
        };
        let m = &notify(full::gcgmessage::Message::FieldUpdate(update))["msg_pack_list"][0]["messages"][0];
        assert_eq!(m["controller_id"], 1);
        assert_eq!(m["DPDKMLHALOI"]["card_list"], json!([1, 2]));
        assert_eq!(m["character_zone"]["card_list"], json!([1, 2]));
        assert_eq!(m["BENLPCKCKLL"]["card_list"], json!([]));
        assert_eq!(m["hand_zone"]["card_list"], json!([]));
        assert!(m.get("BMOKPICFFJK").is_none());
        assert!(m.get("EGFAAHDKNND").is_none());
    }
}
