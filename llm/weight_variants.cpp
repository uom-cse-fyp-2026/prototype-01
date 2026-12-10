#include "weight_variants.hpp"

#include "gguf.h"

#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace nm_llm::multi {
namespace {

constexpr std::array<WeightFormat, weight_count> formats{{
    {"wfp32", GGML_TYPE_F32}, {"w8", GGML_TYPE_Q8_0}, {"w6", GGML_TYPE_Q6_K},
    {"w4", GGML_TYPE_Q4_K}, {"w3", GGML_TYPE_Q3_K}, {"w2", GGML_TYPE_Q2_K},
}};
constexpr const char * identity_key = "nm.variant.source";
constexpr const char * precision_key = "nm.variant.precision";

using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Ggml = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

std::filesystem::path asset_path(const std::filesystem::path & directory, Weight weight) {
    return directory / (std::string(weight_format(weight).name) + ".gguf");
}

Matrix describe(const ggml_tensor & tensor, ggml_type type, int width, int rows) {
    if (width <= 0 || width > max_width || rows <= 0 || width % ggml_blck_size(type) ||
        tensor.type != type || tensor.ne[0] != width || tensor.ne[1] != rows ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !ggml_is_contiguous(&tensor) ||
        tensor.nb[0] != ggml_type_size(type) || tensor.nb[1] != ggml_row_size(type, width)) {
        throw std::runtime_error("Incompatible precision matrix " + std::string(tensor.name));
    }
    return {type, width, rows, tensor.nb[1], tensor.data};
}

class Asset {
public:
    explicit Asset(const std::filesystem::path & path)
        : path_(path), stream_(path, std::ios::binary), gguf_(nullptr, gguf_free), meta_(nullptr, ggml_free) {
        ggml_context * ctx = nullptr;
        gguf_.reset(gguf_init_from_file(path.string().c_str(), {true, &ctx}));
        meta_.reset(ctx);
        if (!stream_ || !gguf_ || !meta_) throw std::runtime_error("Cannot read GGUF " + path_.string());
    }

    void verify(const std::string & identity, Weight weight, std::size_t count) const {
        if (key(identity_key) != identity || key(precision_key) != weight_format(weight).name ||
            gguf_get_n_tensors(gguf_.get()) != static_cast<int64_t>(count)) {
            throw std::runtime_error("Incompatible weight variant identity or tensor count in " + path_.string());
        }
    }

    Matrix matrix(const std::string & name, ggml_type type, int width, int rows) const {
        const auto * tensor = ggml_get_tensor(meta_.get(), name.c_str());
        if (!tensor) throw std::runtime_error("Missing tensor " + name + " in " + path_.string());
        return describe(*tensor, type, width, rows);
    }

    void read(const std::string & name, const Matrix & matrix, void * target) {
        const auto index = gguf_find_tensor(gguf_.get(), name.c_str());
        const auto offset = gguf_get_tensor_offset(gguf_.get(), index);
        const auto start = gguf_get_data_offset(gguf_.get());
        const auto size = matrix.stride * matrix.rows;
        const auto alignment = gguf_get_alignment(gguf_.get());
        const auto file_size = std::filesystem::file_size(path_);
        if (!alignment || offset % alignment || start > file_size || offset > file_size - start ||
            size > file_size - start - offset || size > std::numeric_limits<std::streamsize>::max() ||
            start + offset > std::numeric_limits<std::streamoff>::max()) {
            throw std::runtime_error("Invalid tensor offset or size for " + name + " in " + path_.string());
        }
        stream_.seekg(static_cast<std::streamoff>(start + offset));
        if (!stream_.read(static_cast<char *>(target), static_cast<std::streamsize>(size)) ||
            !ggml_validate_row_data(matrix.type, target, size)) {
            throw std::runtime_error("Invalid tensor data or quantization metadata for " + name);
        }
    }

private:
    std::string key(const char * name) const {
        const auto index = gguf_find_key(gguf_.get(), name);
        if (index < 0 || gguf_get_kv_type(gguf_.get(), index) != GGUF_TYPE_STRING) return {};
        return gguf_get_val_str(gguf_.get(), index);
    }

    std::filesystem::path path_;
    std::ifstream stream_;
    Gguf gguf_;
    Ggml meta_;
};

}  // namespace

const WeightFormat & weight_format(Weight weight) {
    return formats.at(static_cast<std::size_t>(weight));
}

std::string projection_tensor_name(int layer, int projection) {
    return "blk." + std::to_string(layer) + (projection == 0 ? ".ffn_up.weight" : ".ffn_gate.weight");
}

void list_weight_layouts() {
    for (const auto & format : formats)
        std::printf("%s\t%s\t%lld\t%zu\n", format.name, ggml_type_name(format.type),
                    static_cast<long long>(ggml_blck_size(format.type)), ggml_type_size(format.type));
}

Matrix deployment_matrix(const ggml_tensor & tensor, int width, int rows) {
    return describe(tensor, GGML_TYPE_Q4_K, width, rows);
}

bool WeightRegistry::load(const std::filesystem::path & directory, const std::string & identity, Weight weight,
                          const std::vector<int> & layers, int width, int rows, std::size_t budget) {
    const auto index = static_cast<std::size_t>(weight);
    if (format_bytes_.at(index)) return true;
    const auto path = asset_path(directory, weight);
    if (!std::filesystem::exists(path)) return false;
    const auto type = weight_format(weight).type;
    const auto size = ggml_row_size(type, width) * rows;
    if (bytes_ > budget || size > (budget - bytes_) / (layers.size() * 2)) return false;
    Asset input(path);
    input.verify(identity, weight, layers.size() * 2);
    LayerWeights entries{};
    for (const int layer : layers) {
        for (int p = 0; p < 2; ++p) {
            const auto name = projection_tensor_name(layer, p);
            auto & entry = entries.at(layer)[p];
            entry.matrix = input.matrix(name, type, width, rows);
            entry.storage.resize(size);
            if (reinterpret_cast<std::uintptr_t>(entry.storage.data()) % GGML_MEM_ALIGN)
                throw std::runtime_error("Misaligned resident weight storage");
            input.read(name, entry.matrix, entry.storage.data());
            entry.matrix.data = entry.storage.data();
        }
    }
    entries_[index] = std::move(entries);
    format_bytes_[index] = size * layers.size() * 2;
    bytes_ += format_bytes_[index];
    return true;
}

const Matrix & WeightRegistry::get(int layer, int projection, Weight weight) const {
    return entries_.at(static_cast<std::size_t>(weight)).at(layer).at(projection).matrix;
}

void pack_variants(const std::filesystem::path & source, const std::filesystem::path & directory,
                   const std::string & identity, const std::vector<int> & layers, int width, int rows) {
    if (identity.empty() || layers.empty() || width <= 0 || width > max_width ||
        width % 256 || rows <= 0 ||
        static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() / width / sizeof(float)) {
        throw std::runtime_error("Invalid weight variant packing dimensions or identity");
    }
    std::array<bool, max_layers> seen{};
    for (const int layer : layers) {
        if (layer < 0 || layer >= max_layers || seen[layer]) throw std::runtime_error("Invalid packing layers");
        seen[layer] = true;
    }
    std::filesystem::create_directories(directory);
    Asset input(source);
    std::vector<float> reference(static_cast<std::size_t>(width) * rows);
    // Each output contains only the chosen gate/up projections, using the pinned GGML row quantizers.
    for (std::size_t i = 0; i < formats.size(); ++i) {
        const auto weight = static_cast<Weight>(i);
        if (weight == Weight::w4) continue;
        const auto & format = formats[i];
        const auto stride = ggml_row_size(format.type, width);
        const auto count = layers.size() * 2;
        Gguf output(gguf_init_empty(), gguf_free);
        const auto padded_size = (stride * rows + 63) / 64 * 64;
        Ggml tensors(ggml_init({count * (ggml_tensor_overhead() + padded_size), nullptr, false}), ggml_free);
        if (!output || !tensors) throw std::runtime_error("Could not allocate weight packing context");
        gguf_set_val_str(output.get(), identity_key, identity.c_str());
        gguf_set_val_str(output.get(), precision_key, format.name);
        const auto pack = ggml_get_type_traits(format.type)->from_float_ref;
        if (!pack && format.type != GGML_TYPE_F32) throw std::runtime_error("Missing GGML weight quantizer");
        for (const auto layer : layers) {
            for (int p = 0; p < 2; ++p) {
                const auto name = projection_tensor_name(layer, p);
                auto * tensor = ggml_new_tensor_2d(tensors.get(), format.type, width, rows);
                ggml_set_name(tensor, name.c_str());
                const auto matrix = input.matrix(name, GGML_TYPE_F32, width, rows);
                if (format.type == GGML_TYPE_F32) {
                    input.read(name, matrix, tensor->data);
                } else {
                    input.read(name, matrix, reference.data());
                    for (int row = 0; row < rows; ++row) {
                        pack(reference.data() + static_cast<int64_t>(row) * width,
                             static_cast<unsigned char *>(tensor->data) + row * stride, width);
                    }
                }
                if (!ggml_validate_row_data(format.type, tensor->data, stride * rows)) {
                    throw std::runtime_error("Quantizer produced invalid data for " + name);
                }
                gguf_add_tensor(output.get(), tensor);
            }
        }
        const auto path = asset_path(directory, weight);
        if (!gguf_write_to_file(output.get(), path.string().c_str(), false))
            throw std::runtime_error("Could not write " + path.string());
    }
}

}  // namespace nm_llm::multi
