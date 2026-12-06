// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/layout.hpp"

#include "archi/artifact/model_spec.hpp"
#include "weights/model_layout_b70.hpp"
#include "runtime/conv_misc_m20_b70.hpp"

namespace archi::core {
namespace {
namespace ml = archi_own::model_layout_b70;
namespace mm = archi_own::conv_misc_m20_b70;
constexpr ml::KindCodes kKinds{(int) WeightKind::F32, (int) WeightKind::Bf16InF32};

struct TableView {
    const WeightTable& t;
    const WeightRef* find(const std::string& name) const { return t.find(name); }
};
}

std::string LayerView::name(const char* suffix) const { return ml::tensor_name(layer_, suffix); }
bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err) {
    return ml::check_layer(TableView{table}, mm::own_geometry<ml::Geometry>(g), kKinds, layer, err);
}
bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) { return ml::check_all(TableView{table}, mm::own_geometry<ml::Geometry>(g), kKinds, err); }

bool geometry_from_spec(const archi::ModelSpec& s, ModelGeometry& g, std::string& err) {
    ml::Geometry o;
    return mm::then(ml::geometry_from_spec(s, s.arch == archi::ModelArch::Qwen4Exp, o, err), [&] {
        g = ModelGeometry{};
        g.n_expert = o.n_expert;
    });
}

}
