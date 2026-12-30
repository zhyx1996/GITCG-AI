// Export only public rule metadata needed for a player-view reconstruction.
import "./compat.mjs";
import getData from "@gi-tcg/data";
import { writeFileSync } from "node:fs";

const version = "v7.3.0";
const data = getData(version);
const costs = {}, equipment = {}, techniques = {}, characterTags = {};
const cardTags = {}, attachmentTags = {}, special = {};
const barrierWhilePresent = [], usageVisible = [];
const bits = (e, names) => names.reduce((v, name, i) => v | (Number(e.tags.includes(name)) << i), 0);
for (const [id, e] of data.entities) {
  const play = e.skills.find(s => s.skillType === "playCard");
  if (play) costs[id] = [...play.initiativeSkillConfig.requiredCost];
  if (e.type === "equipment") {
    equipment[id] = e.tags.includes("artifact") ? 2 : e.tags.includes("weapon") ? 1 :
                    e.tags.includes("technique") ? 3 : 0;
  }
  const skills = e.skills.filter(s => s.triggerOn === "initiative" &&
    s.skillType !== "playCard" && !s.initiativeSkillConfig.hidden);
  if (skills.length) techniques[id] = skills.map(s => [s.id, ...s.initiativeSkillConfig.requiredCost]);
  const character = bits(e, ["shield", "barrier", "disableSkill", "nightsoulsBlessing", "bondOfLife"]);
  if (character) characterTags[id] = character;
  // A surviving one-use barrier may have no public counter at all.
  if ((character & 2) && e.disposeWhenUsageIsZero && e.varConfigs.usage?.initialValue > 0)
    barrierWhilePresent.push(id);
  if (e.visibleVarName === "usage") usageVisible.push(id);
  const card = bits(e, ["abyss", "conductive"]);
  if (card) cardTags[id] = card;
}
for (const [id, a] of data.attachments) {
  const card = bits(a, ["abyss", "conductive"]);
  if (card) attachmentTags[id] = card;
}
for (const [id, ch] of data.characters) {
  if (ch.specialEnergy) special[id] = ch.specialEnergy;
}
const result = {version, costs, equipment, techniques, characterTags, cardTags, attachmentTags, special,
  barrierWhilePresent, usageVisible};
writeFileSync(new URL("./capture-definitions.json", import.meta.url),
  JSON.stringify(result).replaceAll('],"', '],\n"') + "\n");
