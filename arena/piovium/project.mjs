import './compat.mjs';
/** Stateless rules projection. Only accepts already redacted V2 entities. */
import { Game, StateSymbol, EntryStatus, Aura, ActionValidity as V } from "@gi-tcg/core";
import getData from "@gi-tcg/data";
import { createInterface } from "node:readline";

const version = "v7.3.0";
const data = getData(version);
const faces = ["", "cryo", "hydro", "pyro", "electro", "anemo", "geo", "dendro", "omni"];
console.log = console.warn; // stdout is the JSONL response channel.

async function project(row) {
  const issues = new Set();
  const refs = new Map();
  const sides = ["self", "opponent"];
  const group = (side, kind) => row.entities.filter(e => e.side === side && e.kind === kind);
  const hand = group("self", "hand_card").filter(e => {
    if (data.entities.has(e.card_id)) return true;
    issues.add("unknown_hand:" + e.ref);
    return false;
  });
  const decks = sides.map((side, i) => ({
    characters: group(side, "character").map(e => e.card_id),
    cards: i ? [] : hand.map(e => e.card_id), noShuffle: true
  }));
  const state = Game.createInitialState({data, decks, versionBehavior:version});
  state.phase = "action";
  state.currentTurn = 0;
  state.roundNumber = row.global.round;
  let uid = 100000;
  for (const [i, side] of sides.entries()) {
    const p = state.players[i];
    const team = group(side, "team")[0].features;
    p.declaredEnd = i === 1 && !!row.global.opp_ended_round;
    p.hasDefeated = !!row.defeated?.[i];
    p.legendUsed = !!row.legend?.[i];
    if (i === 1) {
      // Only the public hand length is known. No opponent card definitions.
      p.hands = Array.from({length: team.hand_count ?? 0}, () => ({
        [StateSymbol]:"entity",id:uid++,entryStatus:EntryStatus.Settled,
        definition:{id:0,type:"eventCard",skills:[],tags:[],varConfigs:{}},variables:{},attachments:[]
      }));
    }
    if (i === 0) {
      if(row.initial) p.initialPile=row.initial.map(id=>data.entities.get(id)).filter(Boolean);
      // The initializer moves legends to the front. Restore observed slots, including duplicates.
      p.hands = hand.map(e => {
        const j = p.pile.findIndex(c => c.definition.id === e.card_id);
        if (j < 0) throw Error("hand mismatch");
        const [card] = p.pile.splice(j,1);
        refs.set(card.id, e.ref);
        card.entryStatus = EntryStatus.Settled;
        for(const id of row.attachments?.[e.features.slot] ?? []) {
          const definition=data.attachments.get(id);
          if(!definition){issues.add("unknown_attachment:"+id);continue}
          const variables=Object.fromEntries(Object.entries(definition.varConfigs).map(([k,v])=>[k,v.initialValue]));
          card.attachments.push({[StateSymbol]:"attachment",id:uid++,definition,variables});
        }
        return card;
      });
      p.dice = faces.flatMap((f,k) => Array(team["dice_"+f] ?? 0).fill(k));
      p.canCharged = p.dice.length % 2 === 0;
    }
    for (const e of group(side, "character")) {
      const f = e.features;
      const c = p.characters[f.slot];
      if (!c || c.definition.id !== e.card_id || f.hp == null) throw Error("incomplete character");
      refs.set(c.id,e.ref);
      if (f.active) p.activeCharacterId = c.id;
      c.entryStatus = EntryStatus.Settled;
      const v = c.variables;
      if (e.card_id === 1203 && row.spentSwitch?.includes(e.ref)) v.usagePerRound1 = 0;
      const aura = Object.entries(Aura).filter(([key])=> f["aura_"+key.toLowerCase()]).map(([,n])=>n);
      Object.assign(v,{health:f.hp,alive:+!!f.alive,energy:f.energy ?? 0,
        maxHealth:f.max_hp ?? v.maxHealth,maxEnergy:f.max_energy ?? v.maxEnergy,
        aura:aura.includes(Aura.Cryo) && aura.includes(Aura.Dendro) ? Aura.CryoDendro : aura[0] ?? 0});
      for (const r of row.resources) if (r.owner === e.ref && r.special && Object.hasOwn(v,r.name)) v[r.name]=r.value;
    }
    if (!p.activeCharacterId) throw Error("missing active");
    for (const e of row.entities) {
      if (e.side !== side || !["equipment","status","support","summon"].includes(e.kind)) continue;
      const def = data.entities.get(e.card_id);
      const attached = e.ref.startsWith(side+"/character/");
      const zone = attached ? p.characters[e.features.slot].entities :
        ({status:p.combatStatuses,support:p.supports,summon:p.summons})[e.kind];
      if (!def || !zone || !(attached ? ["equipment","status"].includes(def.type) :
          def.type === (e.kind === "status" ? "combatStatus" : e.kind))) {
        issues.add("unmapped:"+e.ref);
        continue;
      }
      const variables = Object.fromEntries(Object.entries(def.varConfigs).map(([k,v])=>[k,v.initialValue]));
      if (row.spentSwitch?.includes(e.ref) && "usagePerRound" in variables) variables.usagePerRound = 0;
      if ("usage" in variables) variables.usage = e.features.uses ?? e.features.shield ?? variables.usage;
      for (const r of row.resources) {
        if (r.owner === e.ref && Object.hasOwn(variables,r.name)) variables[r.name] = r.value;
      }
      const entity = {[StateSymbol]:"entity",id:uid++,definition:def,variables,attachments:[],entryStatus:EntryStatus.Settled};
      refs.set(entity.id,e.ref);
      zone.push(entity);
    }
  }
  const actions = [];
  for (const a of await new Game(state,{errorLevel:"toleratePreview"}).availableActions()) {
    // Wire quotes supersede simulated discounts. Other rule rejections stand.
    if (a.validity !== V.VALID && !(a.validity === V.NO_DICE && a.type !== "elementalTuning")) continue;
    const targets = (a.targets ?? []).map(t=>refs.get(t.id));
    if (a.type === "switchActive") targets.push(refs.get(a.to.id));
    if (a.type === "useSkill" && a.mainDamageTargetId != null && refs.has(a.mainDamageTargetId)) {
      const main = refs.get(a.mainDamageTargetId);
      if (!targets.includes(main)) targets.push(main);
    }
    if (targets.includes(undefined)) { issues.add("unknown_target"); continue; }
    actions.push({type:a.type,fast:+!!a.fast,targets,source:refs.get(a.card?.id ?? a.skill?.caller?.id),
      skill:a.skill?.definition.id,element:faces[a.result],any:!!a.allowTuningAnyDice});
  }
  const active = group("self","character").find(e=>e.features.active);
  const buttons = (data.characters.get(active?.card_id)?.skills ?? [])
    .filter(s=>s.triggerOn==="initiative").map(s=>s.id);
  return {actions,issues:[...issues],buttons};
}
for await (const line of createInterface({input:process.stdin})) {
  try { process.stdout.write(JSON.stringify(await project(JSON.parse(line)))+"\n"); }
  catch (e) { process.stdout.write(JSON.stringify({error:String(e).slice(0,180)})+"\n"); }
}
