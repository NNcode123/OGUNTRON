#include <cassert>
#include <cstddef>
#include <stdexcept>

#include "include/VectorRef.hpp"

struct Tracked
{
    static int alive;

    explicit Tracked(int value) : value(value)
    {
        ++alive;
    }

    Tracked(const Tracked& other) : value(other.value)
    {
        ++alive;
    }

    Tracked(Tracked&& other) noexcept : value(other.value)
    {
        other.value = -1;
        ++alive;
    }

    ~Tracked()
    {
        --alive;
    }

    int value;
};

int Tracked::alive = 0;

struct ThrowOnCopy
{
    static int alive;
    static int copies_before_throw;

    explicit ThrowOnCopy(int value) : value(value)
    {
        ++alive;
    }

    ThrowOnCopy(const ThrowOnCopy& other) : value(other.value)
    {
        if (copies_before_throw == 0)
        {
            throw std::runtime_error("copy failed");
        }
        if (copies_before_throw > 0)
        {
            --copies_before_throw;
        }
        ++alive;
    }

    ~ThrowOnCopy()
    {
        --alive;
    }

    int value;
};

int ThrowOnCopy::alive = 0;
int ThrowOnCopy::copies_before_throw = -1;

struct LifetimeTracked
{
    static int alive;
    static int constructions;
    static int destructions;

    LifetimeTracked()
    {
        ++alive;
        ++constructions;
    }

    explicit LifetimeTracked(int value) : value(value)
    {
        ++alive;
        ++constructions;
    }

    LifetimeTracked(const LifetimeTracked& other) : value(other.value)
    {
        ++alive;
        ++constructions;
    }

    LifetimeTracked(LifetimeTracked&& other) noexcept : value(other.value)
    {
        other.value = -1;
        ++alive;
        ++constructions;
    }

    ~LifetimeTracked()
    {
        --alive;
        ++destructions;
    }

    int value = 0;
};

int LifetimeTracked::alive = 0;
int LifetimeTracked::constructions = 0;
int LifetimeTracked::destructions = 0;

void test_constructor_failure()
{
    {
        ThrowOnCopy value(42);
        ThrowOnCopy::copies_before_throw = 2;

        bool threw = false;
        try
        {
            VectorRef<ThrowOnCopy, 2> values(5, value);
        }
        catch (const std::runtime_error&)
        {
            threw = true;
        }

        assert(threw);
        assert(ThrowOnCopy::alive == 1);
    }

    assert(ThrowOnCopy::alive == 0);
    ThrowOnCopy::copies_before_throw = -1;
}

void test_sbo_lifetimes()
{
    LifetimeTracked::alive = 0;
    LifetimeTracked::constructions = 0;
    LifetimeTracked::destructions = 0;

    {
        VectorRef<LifetimeTracked, 2> values;
        LifetimeTracked* inline_storage = values.ptr_begin();
        assert(values.capacity() == 2);

        values.emplace_back(10);
        values.emplace_back(20);
        assert(values.ptr_begin() == inline_storage);
        assert(LifetimeTracked::alive == 2);

        values.emplace_back(30);
        assert(values.size() == 3);
        assert(values.ptr_begin() != inline_storage);
        assert(LifetimeTracked::alive == 3);

        values.resize(1);
        assert(values.size() == 1);
        assert(LifetimeTracked::alive == 1);

        values.resize(2);
        assert(values.size() == 2);
        assert(LifetimeTracked::alive == 2);

        values.resize(4);
        assert(values.size() == 4);
        assert(LifetimeTracked::alive == 4);
        values.resize(2);
        assert(LifetimeTracked::alive == 2);

        values.clear();
        assert(values.empty());
        assert(values.capacity() == 2);
        assert(values.ptr_begin() == inline_storage);
        assert(LifetimeTracked::alive == 0);

        values.emplace_back(40);
        values.emplace_back(50);
        assert(values.ptr_begin() == inline_storage);
        assert(LifetimeTracked::alive == 2);

        values.resize(1);
        assert(LifetimeTracked::alive == 1);
        values.clear();
        assert(LifetimeTracked::alive == 0);
        assert(LifetimeTracked::constructions == LifetimeTracked::destructions);
    }

    assert(LifetimeTracked::alive == 0);
    assert(LifetimeTracked::constructions == LifetimeTracked::destructions);
}

void test_zero_inline_capacity_growth()
{
    {
        VectorRef<Tracked, 0> values;
        assert(values.capacity() == 0);
        assert(values.empty());

        values.emplace_back(7);
        assert(values.size() == 1);
        assert(values.capacity() == 1);
        assert(values[0].value == 7);

        values.push_back(Tracked(8));
        assert(values.size() == 2);
        assert(values.capacity() == 2);
        assert(values[1].value == 8);

        values.clear();
        assert(values.empty());
        assert(values.capacity() == 0);
    }

    assert(Tracked::alive == 0);
}

int main()
{
    constexpr std::size_t item_count = 4096;

    {
        VectorRef<Tracked, 4> values;
        assert(values.empty());

        for (std::size_t i = 0; i < item_count; ++i)
        {
            if (i % 2 == 0)
            {
                values.emplace_back(static_cast<int>(i));
            }
            else
            {
                Tracked value(static_cast<int>(i));
                values.push_back(value);
            }
        }

        assert(values.size() == item_count);
        assert(values.capacity() >= item_count);

        std::size_t index = 0;
        const auto& const_values = values;
        for (const auto& value : const_values)
        {
            assert(value.value == static_cast<int>(index));
            ++index;
        }
        assert(index == item_count);

        auto it = values.begin();
        auto previous = it++;
        assert(previous->value == 0);
        assert(it->value == 1);
        it += 100;
        assert(it->value == 101);
        it -= 50;
        assert(it->value == 51);

        auto last = values.end();
        --last;
        assert(last->value == static_cast<int>(item_count - 1));

        for (std::size_t removed = 0; removed < 16; ++removed)
        {
            values.pop_back();
            assert(values.size() == item_count - removed - 1);
            assert(values.ptr_end()[-1].value == static_cast<int>(item_count - removed - 2));
        }

        assert(Tracked::alive == static_cast<int>(values.size()));
        values.clear();
        assert(values.empty());
        assert(Tracked::alive == 0);
    }

    assert(Tracked::alive == 0);
    test_constructor_failure();
    test_sbo_lifetimes();
    test_zero_inline_capacity_growth();
}
