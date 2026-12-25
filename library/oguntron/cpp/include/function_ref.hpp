// adapted from Pytorch's c10::function_ref<...>

template <typename func_signature> struct func_ref;

template <typename Return_Val, typename... Args>

struct func_ref<Return_Val(Args&&...)>
{

    using func_type = Return_val(Args&&...);

    func_type* func;

  public:
    func_ref() : func(nullptr)
    {
    }

    func_ref(std::nullptr_t) : func(nullptr)
    {
    }

    Return_val invoke(Args&&... args)
    {
        return func_ref(std::foward<Args>(args)...);
    }

    Return_val operator()(Args&&... args)
    {
        return invoke(std::forward<Args>(args)...);
    }
};
