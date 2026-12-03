// Execute the unchanged scripted official Model; no tracing, freezing, eval or fusion.
#include "kernelbench_reference.h"
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/csrc/jit/runtime/graph_executor.h>

namespace kb {
class ScriptReference : public Reference {
    torch::jit::Module module;
public:
    explicit ScriptReference(const std::string& path) : module(torch::jit::load(path, at::kCPU)) {
        torch::jit::setGraphExecutorOptimize(false);
    }
    at::Tensor forward(const std::vector<at::Tensor>& inputs, const std::vector<Argument>& args) override {
        std::vector<c10::IValue> values;
        for (const auto& arg : args) {
            if (arg.kind == 't') values.emplace_back(inputs.at(arg.index));
            else if (arg.kind == 'f') values.emplace_back(arg.value);
            else throw std::runtime_error("unsupported forward argument");
        }
        return module.forward(values).toTensor();
    }
    void bind(const std::string& name, const at::Tensor& tensor) override {
        auto owner = module;
        size_t first = 0;
        for (;;) {
            const auto dot = name.find('.', first);
            if (dot == std::string::npos) { owner.setattr(name.substr(first), tensor); return; }
            owner = owner.attr(name.substr(first, dot - first)).toModule();
            first = dot + 1;
        }
    }
};
std::unique_ptr<Reference> load_reference(const std::string& path) {
    return std::make_unique<ScriptReference>(path);
}
}
