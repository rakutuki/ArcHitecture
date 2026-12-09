// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/core/layout.cpp - Wave 3b: Q4 (Qwen4-35B-A3B) model layout facade.

#include "archi/core/layout.hpp"

#include "archi/artifact/model_spec.hpp"
#include "weights/model_layout_q4.hpp"
#include "runtime/conv_misc_m20_b70.hpp"

namespace archi::core {
namespace {
namespace ml = archi_own::model_layout_q4;
namespace mm = archi_own::conv_misc_m20_b70;
constexpr ml::KindCodes kKinds{(int) WeightKind::F32, (int) WeightKind::Bf16InF32};

static_assert(ModelGeometry{}.n_embd == 2048, "Q4 layout requires n_embd == 2048");
static_assert(ModelGeometry{}.n_layers == 40, "Q4 layout requires n_layers == 40");
static_assert(ModelGeometry{}.n_expert == 256, "Q4 layout requires n_expert == 256");
static_assert(ModelGeometry{}.n_ff == 512, "Q4 layout requires n_ff == 512");
static_assert(ModelGeometry{}.n_head == 16, "Q4 layout requires n_head == 16");
static_assert(ModelGeometry{}.ssm_v_heads == 32, "Q4 layout requires ssm_v_heads == 32");
static_assert(ml::Geometry{}.n_embd == 2048 && ml::Geometry{}.n_layers == 40 && ml::Geometry{}.n_expert == 256,
              "model_layout_q4 Geometry mismatch");

struct TableView {
    const WeightTable& t;
    const WeightRef* find(const std::string& name) const { return t.find(name); }
};
}  // namespace

std::string LayerView::name(const char* suffix) const { return ml::tensor_name(layer_, suffix); }
bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err) {
    return ml::check_layer(TableView{table}, mm::own_geometry<ml::Geometry>(g), kKinds, layer, err);
}
bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) {
    return ml::check_all(TableView{table}, mm::own_geometry<ml::Geometry>(g), kKinds, err);
}

bool geometry_from_spec(const archi::ModelSpec& s, ModelGeometry& g, std::string& err) {
    ml::Geometry o;
    return mm::then(ml::geometry_from_spec(s, s.arch == archi::ModelArch::Qwen4Exp, o, err), [&] {
        g = ModelGeometry{};
        g.n_expert = o.n_expert;
    });
}

}  // namespace archi::core
