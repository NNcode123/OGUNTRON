#pragma once

#include <library/oguntron/cpp/Tensor/dtype.hpp>

class Tensor;

namespace gpu_itr
{

void fill(const ::Tensor& output, DType type, const void* value);
void ones(const ::Tensor& output);
void zeros(const ::Tensor& output);

} // namespace gpu_itr


