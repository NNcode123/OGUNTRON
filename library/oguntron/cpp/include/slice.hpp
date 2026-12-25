#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include "itr.hpp"

using namespace detail;

using int64_t = std::int64_t;

struct SlicePlan
{
    std::vector<size_t> dim;
    std::vector<int64_t> strides;
    size_t start_index = 0;
    size_t size = 0;
};

struct AxisInfo
{

    enum class State : uint8_t
    {
        Slice,
        Index,
        Range
    };

    State state;

    int64_t index = 0;

    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;

    const int64_t* fancy = nullptr;

    size_t size = 0;

    // Integer indexing
    AxisInfo(int64_t index) : state(State::Index), index(index)
    {
    }

    // Slice indexing
    AxisInfo(int64_t start, int64_t stop, int64_t step = 1)
        : state(State::Slice), start(start), stop(stop), step(step)
    {
    }

    // Fancy indexing
    AxisInfo(const int64_t* fancy, size_t size) : state(State::Range), fancy(fancy), size(size)
    {
    }

    AxisInfo(const std::vector<int64_t>& indices) : AxisInfo(indices.data(), indices.size())
    {
    }

    template <size_t N>
    AxisInfo(const std::array<int64_t, N>& indices) : AxisInfo(indices.data(), N)
    {
    }

    // C-style array
    template <size_t N> AxisInfo(const int64_t (&indices)[N]) : AxisInfo(indices, N)
    {
    }
};

inline std::pair<SlicePlan, std::vector<AxisIter>> analyze_slices(
    const std::vector<size_t>& dim_,
    const std::vector<int64_t>& strides_,
    int64_t offset,
    const std::vector<AxisInfo>& inds,
    bool view_or_gpu_tens = false)

{

    std::vector<size_t> new_dim;

    std::vector<int64_t> new_strides;

    std::vector<AxisIter> axis_iter;

    bool make_axis_iter = !view_or_gpu_tens;

    size_t new_data_size = 1;

    size_t cur_index = offset;

    for (size_t i = 0; i < dim_.size(); ++i)
    {

        AxisIter axis_info;
        if (i < inds.size())
        {
            auto s = inds[i];
            if (s.state == AxisInfo::State::Slice)
            {

                if (s.start < 0)
                    s.start += dim_[i];
                if (s.stop < 0 && !(s.step < 0 && s.stop == -1))
                    s.stop += dim_[i];

                const int64_t span = std::abs(s.stop - s.start);
                const int64_t step = std::abs(s.step);

                size_t len = span / step;

                if (span % step != 0)
                {
                    len += 1;
                }

                new_dim.push_back(len);
                new_strides.push_back(len * strides_[i]);
                new_data_size *= new_dim.back();
                cur_index += s.start * strides_[i];
                if (make_axis_iter)
                {
                    axis_info.dim = len;
                    axis_info.advance = s.step * strides_[i];
                    axis_info.reset_val = axis_info.advance * (len - 1);
                    axis_iter.emplace_back(axis_info);
                }
            }
            else if (s.state == AxisInfo::State::Index)
            {

                if (s.index < 0)
                    s.index += dim_[i];

                cur_index += s.index * strides_[i];
            }
            else if (s.state == AxisInfo::State::Range)
            {

                new_dim.push_back(s.size);
                cur_index += s.fancy[0] * strides_[i];
                new_data_size *= new_dim.back();

                if (make_axis_iter)
                {

                    axis_info.diffs.resize(s.size-1);

                    for (size_t ind = 0; ind + 1 < s.size; ++ind)
                    {
                        axis_info.diffs[ind] = (s.fancy[ind + 1] - s.fancy[ind]) * strides_[i];
                    }

                    axis_info.reset_val = (s.fancy[s.size - 1] - s.fancy[0]) * strides_[i];
                    axis_info.dim = s.size;
                    axis_iter.emplace_back(axis_info);
                }
            }
        }
        else
        {
            new_dim.push_back(dim_[i]);
            new_strides.push_back(strides_[i]);
            new_data_size *= dim_[i];

            if (make_axis_iter)
            {
                axis_info.advance = strides_[i];
                axis_info.reset_val = (dim_[i] - 1) * strides_[i];
                axis_info.dim = dim_[i];
                axis_iter.emplace_back(axis_info);
            }
        }
    }

    return {SlicePlan{.dim = std::move(new_dim),
                      .strides = new_strides,
                      .start_index = cur_index,
                      .size = new_data_size},
            axis_iter};
}
