#pragma once

class Tensor;

struct grad_helper
{

    bool requires_grad = false;

  public:
    grad_helper(bool state) noexcept : requires_grad(state)
    {
    }

    static void attach_grad(Tensor& t) noexcept;

    static void set_grad_enabled(bool enabled) noexcept;

    static bool is_grad_enabled() noexcept;

    static bool get_grad_state() noexcept;

    static void retain_grad_(Tensor& t) noexcept;
};

struct grad_state
{

    bool prev_grad;
    bool restored = false;

  public:
    grad_state(bool state) : prev_grad(grad_helper::get_grad_state())
    {
        grad_helper::set_grad_enabled(state);
    }

    void restore() noexcept
    {

        grad_helper::set_grad_enabled(prev_grad);
        restored = true;
    }

    ~grad_state()
    {

        if (!restored)
        {
            restore();
        }
    }
};
