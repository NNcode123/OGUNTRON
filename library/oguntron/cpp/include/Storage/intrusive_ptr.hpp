
#pragma once
#include <atomic>
#include <type_traits>
#include <cassert>
#include <stdexcept>
#include <concepts>
#include <utility>
#include "Allocator.hpp"

class refcount
{

    /*
    Note the reference counts are mutable to allow modification in const member functions.
    */
    mutable std::atomic<int32_t> ref_count{0};

    mutable std::atomic<int32_t> weak_ref_count{0};

  public:
    refcount() = default;

    void incref() const
    {
        /*std::cout << "current.count: " << ref_count.load() << std::endl;
        std::cout << "new.count: " << ref_count.load() << std::endl;*/
        ref_count.fetch_add(1, std::memory_order_relaxed);
    }

    void decref() const
    {

        // std::cout << "current.count:" << ref_count.load() << std::endl;

        if (ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            /*
            std::cout << "new.count:" << ref_count.load() << std::endl;
            std::cout << "Deleting underlying storage at memor adress:" << this << std::endl;
            */
            delete this;
        }
    }

    void weak_incref() const
    {
        weak_ref_count.fetch_add(1, std::memory_order_relaxed);
    }

    void weak_decref() const
    {
        // Weak pointers are guaranteed not to outlive their owning strong pointer, so this never
        // deletes the object.
        weak_ref_count.fetch_sub(1, std::memory_order_acq_rel);
    }

    int32_t strong_ref_cnt() const
    {
        return ref_count.load(std::memory_order_acquire);
    }

    int32_t weak_ref_cnt() const
    {
        return weak_ref_count.load(std::memory_order_acquire);
    }

  protected:
    virtual ~refcount() = default;
};

class Storage : public refcount
{
    static DataPtr allocate_data(Allocator* allocator, size_t bytes)
    {

        return allocator->allocate(bytes);
    }

    DataPtr data_;

    size_t bytes_size_;

  public:
    Storage(DataPtr&& data, size_t bytes_size) : data_(std::move(data)), bytes_size_(bytes_size)
    {
    }

    template <typename U>
        requires(!std::is_base_of_v<Allocator, U>)
    Storage(U* buffer, void (*dtor)(void*), size_t size)
        : data_(buffer, dtor, size, Device::CPU), bytes_size_(size)
    {
    }

    template <typename V>
    Storage(V* buffer, size_t size)
        : Storage(
              buffer,
              [](void* ptr)
              {
                  delete static_cast<V*>(ptr);
              },
              size)
    {
    }

    Storage(Allocator* allocator, size_t bytes)
        : data_(allocate_data(allocator, bytes)), bytes_size_(data_.bytes_size)
    {
    }

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    Storage(Storage&&) = delete;
    Storage& operator=(Storage&&) = delete;

    void* get()
    {
        return data_.buffer;
    }

    const void* get() const {
        return data_.buffer;
    }

    template <typename U> U* get_typed()
    {
        return static_cast<U*>(data_.buffer);
    }

    template <typename U> const U* get_typed() const {
        return static_cast<U*>(data_.buffer);
    }

    size_t bytes()
    {
        return bytes_size_;
    }

    Device device() const {
        return data_.getDevice();
    }
    


  protected:
    ~Storage() override = default;
};

template <typename Der>
concept IS_REF_COUNTED = std::is_base_of_v<refcount, Der>;

template <typename T> class pyq_intrusive_ptr
{

    T* storage;

    /*
   static_assert(
       std::is_base_of_v<refcount,T>, "Error with class type"
   );
   */

    template <typename U> friend class pyq_intrusive_ptr;

  public:
    pyq_intrusive_ptr(T* stg)
    {
        storage = stg;
        retain();
    }

    pyq_intrusive_ptr(decltype(nullptr)) : storage(nullptr)
    {
    }

    template <typename U> pyq_intrusive_ptr(const pyq_intrusive_ptr<U>& ptr)
    {
        storage = ptr.storage;
        retain();
    }

    template <typename... Args>
        requires(!std::same_as<std::remove_cvref_t<Args>, pyq_intrusive_ptr> &&
                 ...) /*&& std::constructible_from<T, Args...>*/

    explicit pyq_intrusive_ptr(Args&&... args)
    {
        storage = new T(std::forward<Args>(args)...);
        retain();
    }

    explicit operator bool() const noexcept
    {
        // std::cout << "intrusive_ptr this = " << this << '\n';
        // std::cout << "ptr = " << storage << '\n';
        return storage != nullptr;
    }

    T* operator->() const
    {
        return storage;
    }

    T& operator*() const
    {
        return *storage;
    }

    pyq_intrusive_ptr() : storage(nullptr)
    {
    }

    T* storage_ptr() const noexcept
    {
        return storage;
    }

    const T* const_storage_ptr() const noexcept
    {
        return storage;
    }

    void retain() noexcept
    {
        if (storage)
            storage->incref();
    }

    void reset_ref() noexcept
    {
        if (storage)
            storage->decref();
    }

    void reset() noexcept
    {
        reset_ref();
        storage = nullptr;
    }

    pyq_intrusive_ptr(const pyq_intrusive_ptr&);

    pyq_intrusive_ptr(pyq_intrusive_ptr&&);

    pyq_intrusive_ptr& operator=(pyq_intrusive_ptr&&) noexcept;

    pyq_intrusive_ptr& operator=(const pyq_intrusive_ptr&) noexcept;

    template <typename U> pyq_intrusive_ptr& operator=(const pyq_intrusive_ptr<U>&) noexcept;

    ~pyq_intrusive_ptr();
};

template <typename T> class weak_intrusive_ptr
{
    T* ref_ptr;
    /*
    static_assert(
        std::is_base_of_v<refcount,T>, "Error with class type"
    );
    */

    template <typename U> friend class pyq_intrusive_ptr;

    template <typename U> friend class weak_intrusive_ptr;

  public:
    weak_intrusive_ptr() noexcept : ref_ptr(nullptr)
    {
    }
    weak_intrusive_ptr(std::nullptr_t) noexcept : ref_ptr(nullptr)
    {
    }

    template <typename U>
    explicit weak_intrusive_ptr(const pyq_intrusive_ptr<U>& own_ptr)
        : ref_ptr(own_ptr.storage_ptr())
    {
        retain();
    }

    weak_intrusive_ptr(const weak_intrusive_ptr&);
    weak_intrusive_ptr(weak_intrusive_ptr&&) noexcept;
    weak_intrusive_ptr& operator=(const weak_intrusive_ptr&) noexcept;
    weak_intrusive_ptr& operator=(weak_intrusive_ptr&&) noexcept;
    weak_intrusive_ptr& operator=(const pyq_intrusive_ptr<T>& other) noexcept;
    ~weak_intrusive_ptr();

    pyq_intrusive_ptr<T> lock()
    {
        if (ref_ptr)
            return pyq_intrusive_ptr<T>(ref_ptr);

        return pyq_intrusive_ptr<T>();
    }

    void reset() noexcept
    {
        if (ref_ptr)
        {
            ref_ptr->weak_decref();
        }
        ref_ptr = nullptr;
    }

    void retain()
    {
        if (ref_ptr)
        {
            ref_ptr->weak_incref();
        }
    }
};

class StorageRef
{

    pyq_intrusive_ptr<Storage> stg_;
    Allocator* allocator_ = nullptr;

  public:
    StorageRef() : stg_(nullptr)
    {
    }

    StorageRef(std::nullptr_t) : stg_(nullptr)
    {
    }

    StorageRef(pyq_intrusive_ptr<Storage> ptr) : stg_(std::move(ptr))
    {
    }

    void* void_data() const noexcept
    {
        return stg_ ? stg_->get() : nullptr;
    }

    template <typename T> T* data_ptr() const noexcept
    {
        return stg_ ? stg_->template get_typed<T>() : nullptr;
    }

    template <typename... Args> StorageRef(Args&&... args) : stg_(std::forward<Args>(args)...)
    {
    }

    size_t nbytes() const noexcept
    {
        return stg_ ? stg_->bytes() : 0;
    }

    Device device() const {
        return stg_ -> device();
    }

    operator bool() const noexcept
    {

        return static_cast<bool>(stg_);
    }
};

#include <library/oguntron/cpp/include/Storage/intrusive_ptr.tpp>
