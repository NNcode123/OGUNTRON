#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>
#include "cpp_utils.hpp"

template <typename T, std::size_t N> class VectorRef
{
  public:
    template <bool Const> class iteratorIMPL
    {

      public:
        using pointer = std::conditional_t<Const, const T*, T*>;
        using ref = std::conditional_t<Const, const T&, T&>;
        using diff_type = std::ptrdiff_t;

      private:
        pointer data;

      public:
        iteratorIMPL() : data(nullptr)
        {
        }

        explicit iteratorIMPL(pointer ptr) : data(ptr)
        {
        }

        pointer operator->() const
        {
            return data;
        }

        ref operator*() const
        {
            return *data;
        }

        iteratorIMPL& operator++()
        {
            ++data;
            return *this;
        }

        iteratorIMPL operator++(int)
        {
            iteratorIMPL temp = *this;
            ++data;
            return temp;
        }

        iteratorIMPL operator--(int)
        {
            iteratorIMPL temp = *this;
            --data;
            return temp;
        }

        iteratorIMPL& operator--()
        {
            --data;
            return *this;
        }

        iteratorIMPL& operator+=(diff_type k)
        {
            data += k;
            return *this;
        }

        iteratorIMPL& operator-=(diff_type k)
        {
            data -= k;
            return *this;
        }

        bool operator!=(const iteratorIMPL& other) const
        {
            return data != other.data;
        }

        iteratorIMPL operator+(diff_type n) const
        {

            auto temp = *this;

            temp += n;

            return temp;
        }

        iteratorIMPL operator-(diff_type n) const
        {
            auto temp = *this;

            temp -= n;

            return temp;
        }
    };

    using iterator = iteratorIMPL<false>;
    using const_iterator = iteratorIMPL<true>;

    VectorRef() = default;

    VectorRef(size_t size, const T& val)
    {

        if (size > N)
        {
            reserve(size);
        }

        T* data_ptr = data();

        size_t i = 0;

        try
        {

            for (i = 0; i < size; ++i)
            {
                ::new (&(data_ptr[i])) T(val);
            }
        }

        catch (...)
        {
            destroy_range(data_ptr, data_ptr + i);
            if (!is_inline_data())
            {
                free_aligned_cpu(data_);
            }
            throw;
        }

        size_ = size;
    }

    iterator begin()
    {
        return iterator(data());
    }

    const_iterator begin() const
    {
        return const_iterator(data());
    }

    iterator end()
    {
        return begin() + size_;
    }

    const_iterator end() const
    {
        return begin() + size_;
    }

    const T* ptr_begin() const
    {
        return data();
    }

    T* ptr_begin()
    {
        return data();
    }

    const T* ptr_end() const
    {
        return data() + size_;
    }

    T* ptr_end()
    {
        return data() + size_;
    }

    T& front()
    {
        return *ptr_begin();
    }

    const T& front() const
    {
        return *ptr_begin();
    }

    T& back()
    {
        return data()[size_ - 1];
    }

    const T& back() const
    {
        return data()[size_ - 1];
    }

    ~VectorRef()
    {
        clear();
    }

    VectorRef(const VectorRef& other);
    VectorRef(VectorRef&& other) noexcept;

    VectorRef& operator=(const VectorRef& other);
    VectorRef& operator=(VectorRef&& other) noexcept;

    template <typename... Args> T& emplace_back(Args&&... args)
    {
        if (size_ == capacity_)
        {
            grow_for_append();
        }

        ::new (ptr_end()) T(std::forward<Args>(args)...);

        size_++;

        return data()[size_ - 1];
    }

    void push_back(const T& value)
    {
        if (size_ == capacity_)
        {
            grow_for_append();
        }

        ::new (ptr_end()) T(value);

        size_++;
    }
    void push_back(T&& value)
    {
        if (size_ == capacity_)
        {
            grow_for_append();
        }

        ::new (ptr_end()) T(std::move(value));

        size_++;
    }

    void pop_back()
    {
        if (size_ > 0)
        {
            (ptr_begin() + size_ - 1)->~T();
            --size_;
        }
    }

    void clear()
    {
        clear_memory();

        data_ = nullptr;

        size_ = 0;

        capacity_ = N;
    }

    void reserve(std::size_t new_capacity)
    {

        if (capacity_ >= new_capacity)
        {
            return;
        }

        grow(new_capacity);
    }

    void resize(size_t new_size)
    {

        if (new_size == size_)
        {
            return;
        }

        else if (new_size < size_)
        {
            destroy_range(ptr_begin() + new_size, ptr_end());
        }

        else
        {

            grow(new_size);

            T* beg_offset = ptr_end();

            size_t u = size_;

            try
            {

                for (; u < new_size; ++u)
                {
                    ::new (beg_offset++) T();
                }
            }

            catch (...)
            {
                destroy_range(ptr_begin() + size_, ptr_begin() + u);
                throw;
            }
        }

        size_ = new_size;
    }

    T& operator[](std::size_t index)
    {
        return ptr_begin()[index];
    }
    const T& operator[](std::size_t index) const
    {
        return ptr_begin()[index];
    }

    std::size_t size() const noexcept
    {
        return size_;
    }
    std::size_t capacity() const noexcept
    {
        return capacity_;
    }
    bool empty() const noexcept
    {
        return size_ == 0;
    }

  private:
    alignas(T) unsigned char inline_buffer_[sizeof(T) * (N > 0 ? N : 1)];

    T* data_ = nullptr;

    std::size_t size_ = 0;

    std::size_t capacity_ = N;

    T* inline_data() noexcept
    {

        return reinterpret_cast<T*>(inline_buffer_);
    }
    const T* inline_data() const noexcept
    {

        return reinterpret_cast<const T*>(inline_buffer_);
    }

    T* data() noexcept
    {
        return is_inline_data() ? inline_data() : data_;
    }

    const T* data() const noexcept
    {
        return is_inline_data() ? inline_data() : data_;
    }

    bool is_inline_data() const
    {
        return data_ == nullptr;
    }

    T* malloc(size_t size, size_t alignment)
    {

        return static_cast<T*>(allocate_aligned_cpu(size * sizeof(T), alignment));
    }

    void grow_for_append()
    {
        if (capacity_ == 0)
        {
            grow(1);
        }
        else
        {
            grow(capacity_ * 2);
        }
    }

    void grow(std::size_t new_capacity)
    {
        T* new_data = malloc(new_capacity, alignof(T));

        T* src_ptr = data();

        try
        {
            copy_range<std::is_trivially_constructible_v<T> && std::is_trivially_copyable_v<T>,
                       std::is_move_constructible_v<T>>(src_ptr, new_data, size_);
        }
        catch (...)
        {
            free_aligned_cpu(new_data);
            throw;
        }

        clear_memory();

        data_ = new_data;

        capacity_ = new_capacity;
    }

    template <bool isTriviallyConstructible, bool isMovable>
    void copy_range(const T* src, T* ptr, size_t size)
    {
        if constexpr (isTriviallyConstructible)
        {
            std::memcpy(ptr, src, size * sizeof(T));
        }
        else
        {
            size_t constructed{0};
            try
            {
                for (; constructed < size; ++constructed)
                {
                    if constexpr (!isMovable)
                    {
                        ::new (static_cast<void*>(ptr + constructed)) T(src[constructed]);
                    }
                    else
                    {
                        ::new (static_cast<void*>(ptr + constructed))
                            T(std::move(src[constructed]));
                    }
                }
            }
            catch (...)
            {
                destroy_range(ptr, ptr + constructed);
                throw;
            }
        }
    }

    void destroy_inline_buffer() noexcept
    {
        T* data_ptr = inline_data();

        for (size_t u = 0; u < size_; ++u)
        {
            data_ptr[u].~T();
        }
    }

    void destroy_heap_buffer(size_t size)
    {
        if (data_ != nullptr)
        {

            for (size_t i = 0; i < size; ++i)
            {
                data_[i].~T();
            }
        }
    }

    void destroy_elements() noexcept
    {
        if (is_inline_data())
        {
            destroy_inline_buffer();
        }
        else
        {
            destroy_heap_buffer(size_);
        }
    }

    void destroy_range(T* begin, T* end)
    {
        while (end != begin)
        {
            --end;
            end->~T();
        }
    }

    void clear_memory() noexcept
    {
        destroy_elements();

        if (!is_inline_data())
        {
            free_aligned_cpu(data_);
        }
    }
};
