import "./compat.mjs";
import getData from "@gi-tcg/data";
import {writeFileSync} from "node:fs";

// Public character definitions only. Never execute filters or inspect a game.
const records = {};
for (const version of ["v7.2.0", "v7.3.0"]) {
  const table = {};
  for (const [id, character] of getData(version).characters) {
    table[id] = character.skills
      .filter(s => s.triggerOn === "initiative" && !s.initiativeSkillConfig.hidden)
      .map(s => [s.id, ...s.initiativeSkillConfig.requiredCost.entries()]);
  }
  records[version] = table;
}
writeFileSync(new URL("../../nextgen/character_skills.json", import.meta.url),
  JSON.stringify(records).replaceAll('],"', '],\n"') + "\n");
