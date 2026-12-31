#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <unordered_map>
namespace py = pybind11;

static int number(const py::dict& data, const char* key) {
    return data.contains(key) ? data[key].cast<int>() : 0;
}

static py::object project(py::list events, py::list characters) {
    if (events.empty()) return py::none();
    std::unordered_map<int, int> slots;
    for (int slot = 0; slot < characters.size(); ++slot)
        slots[characters[slot]["id"].cast<int>()] = slot;
    if (slots.size() != 6 || characters.size() != 6) throw py::value_error("expected six characters");
    std::array<std::array<int, 7>, 6> result{};
    for (auto item : events) {
        auto event = item.cast<py::dict>();
        if (event.size() != 1 || event.contains("preview_hint")) return py::none();
        auto entry = *event.begin();
        auto kind = entry.first.cast<std::string>();
        if (kind != "damage" && kind != "apply_aura" && kind != "modify_entity_var" && kind != "switch_active") continue;
        auto data = entry.second.cast<py::dict>();
        auto field = data.contains("target_id") ? "target_id" : data.contains("entity_id") ? "entity_id" : "character_id";
        auto found = slots.find(number(data, field));
        if (!data.contains(field) || found == slots.end()) {
            if (kind == "modify_entity_var") continue;
            return py::none();
        }
        auto& change = result[found->second];
        auto before = characters[found->second].cast<py::dict>();
        if (kind == "damage") {
            int delta = number(data, "new_health") - number(data, "old_health");
            change[delta > 0] += std::abs(delta);
        }
        if (kind == "damage" || kind == "apply_aura") change[5] |= data.contains("reaction_type");
        if (kind == "switch_active") change[6] = 1;
        if (kind == "modify_entity_var") {
            auto name = data["variable_name"].cast<std::string>();
            int value = number(data, "variable_value");
            if (name == "energy") change[2] = value - number(before, "energy");
            if (name == "alive") change[3] = !value && !number(before, "defeated");
            if (name == "aura") change[4] = value != number(before, "aura");
        }
    }
    return py::cast(result);
}

PYBIND11_MODULE(_public_step, module) {
    module.def("project", &project);
}
