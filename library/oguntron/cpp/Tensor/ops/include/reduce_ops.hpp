#pragma once
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/include/cuda/reduce.cuh>

// This wrapper reduces the tensor along a chosen axis and returns the maximum values as
// a new Tensor with the reduced dimension removed.
Tensor max(const Tensor& t, const std::vector<int>& axis);

// This wrapper reduces the tensor along a chosen axis and returns the minimum values as
// a new Tensor, which is useful for summarizing data in a shape-preserving way.
Tensor min(const Tensor& t, const std::vector<int>& axis);

Tensor sum(const Tensor& t, const std::vector<int>& axis, bool keepdim = true);
