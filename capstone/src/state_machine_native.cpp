/**
 * state_machine_native: std::variant + std::visit dispatch instead of the
 * baseline's if/elif string comparisons on every event.
 */
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <string>
#include <variant>

namespace nb = nanobind;

namespace
{
struct Idle
{
};
struct Tracking
{
};
struct Lost
{
};
struct Expired
{
};
using State = std::variant<Idle, Tracking, Lost, Expired>;

template <class... Ts>
struct overloaded : Ts...
{
    using Ts::operator()...;
};

// Cached Python str objects for the 4 possible state names: on_event() is
// called once per frame, and constructing+converting a fresh std::string
// every call was costing as much as the entire rest of the dispatch.
// Heap-allocated and never freed on purpose: a static nb::str is destroyed at
// process exit, after the interpreter is gone, and Python 3.14 segfaults there.
struct StateNames
{
    nb::str idle{"idle"};
    nb::str tracking{"tracking"};
    nb::str lost{"lost"};
    nb::str expired{"expired"};
};
const StateNames *state_names = nullptr;
} // namespace

class StateMachine
{
public:
    StateMachine() : state_{Idle{}} {}

    nb::str on_event(const std::string &event)
    {
        ++frames_in_state_;

        state_ = std::visit(
            overloaded{
                [&](Idle) -> State
                {
                    if (event == "detect")
                    {
                        frames_in_state_ = 0;
                        return Tracking{};
                    }
                    return Idle{};
                },
                [&](Tracking) -> State
                {
                    if (event == "detect")
                    {
                        frames_in_state_ = 0;
                        return Tracking{};
                    }
                    if (event == "miss")
                    {
                        frames_in_state_ = 0;
                        return Lost{};
                    }
                    return Tracking{};
                },
                [&](Lost) -> State
                {
                    if (event == "detect")
                    {
                        frames_in_state_ = 0;
                        return Tracking{};
                    }
                    if (event == "miss" && frames_in_state_ > 10)
                    {
                        frames_in_state_ = 0;
                        return Expired{};
                    }
                    return Lost{};
                },
                [&](Expired) -> State
                {
                    if (event == "reset")
                    {
                        frames_in_state_ = 0;
                        return Idle{};
                    }
                    return Expired{};
                },
            },
            state_);

        return state();
    }

    [[nodiscard]] nb::str state() const
    {
        return std::visit(
            overloaded{
                [](const Idle &) -> nb::str { return state_names->idle; },
                [](const Tracking &) -> nb::str { return state_names->tracking; },
                [](const Lost &) -> nb::str { return state_names->lost; },
                [](const Expired &) -> nb::str { return state_names->expired; },
            },
            state_);
    }

private:
    State state_;
    int frames_in_state_{0};
};

NB_MODULE(state_machine_native, m)
{
    m.doc() = "Variant-based idle/tracking/lost/expired dispatch (capstone component 4)";
    state_names = new StateNames{};

    nb::class_<StateMachine>(m, "StateMachine")
        .def(nb::init<>())
        .def("on_event", &StateMachine::on_event, nb::arg("event"), nb::lock_self())
        .def("state", &StateMachine::state, nb::lock_self());
}
