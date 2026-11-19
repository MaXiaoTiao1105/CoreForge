#pragma once
#include <ATen/core/Tensor.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace kb {
struct Argument { char kind; int64_t index; double value; };
struct Reference {
    virtual ~Reference() = default;
    virtual at::Tensor forward(const std::vector<at::Tensor>& inputs, const std::vector<Argument>& args) = 0;
    virtual void bind(const std::string& name, const at::Tensor& tensor) = 0;
};
std::unique_ptr<Reference> load_reference(const std::string& path);
}
