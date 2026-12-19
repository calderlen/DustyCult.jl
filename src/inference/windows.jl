"""
One externally selected time window for an occultation event.

Censoring and recovery fields describe knowledge about the event boundary;
they do not create synthetic flux measurements at either boundary.
"""
struct EventWindow
    candidate_id::String
    event_id::String
    t_start::Float64
    t_end::Float64
    t_peak::Union{Nothing,Float64}
    left_censored::Bool
    right_censored::Bool
    recovery_left::Bool
    recovery_right::Bool
    gap_intervals::Vector{Tuple{Float64,Float64}}
    metadata::Dict{String,Any}
end

function EventWindow(
    candidate_id,
    event_id,
    t_start,
    t_end;
    t_peak=nothing,
    left_censored=false,
    right_censored=false,
    recovery_left=false,
    recovery_right=false,
    gap_intervals=Tuple{Float64,Float64}[],
    metadata=Dict{String,Any}(),
)
    candidate = strip(string(candidate_id))
    event = strip(string(event_id))
    isempty(candidate) && throw(ArgumentError("event-window candidate_id cannot be empty"))
    isempty(event) && throw(ArgumentError("event-window event_id cannot be empty"))
    t_start = Float64(t_start)
    t_end = Float64(t_end)
    isfinite(t_start) && isfinite(t_end) && t_start < t_end || throw(ArgumentError(
        "an event window requires finite t_start < t_end",
    ))
    peak = t_peak === nothing ? nothing : Float64(t_peak)
    peak === nothing || isfinite(peak) || throw(ArgumentError("event peak time must be finite"))
    peak === nothing || t_start <= peak <= t_end || throw(ArgumentError(
        "event peak time must lie inside the event window",
    ))
    gaps = Tuple{Float64,Float64}[]
    for interval in gap_intervals
        left, right = Float64(interval[1]), Float64(interval[2])
        isfinite(left) && isfinite(right) && left <= right || throw(ArgumentError(
            "event gap intervals require finite ordered endpoints",
        ))
        t_start <= left && right <= t_end || throw(ArgumentError(
            "event gap intervals must lie inside the event window",
        ))
        push!(gaps, (left, right))
    end
    sort!(gaps; by=first)
    for index in 2:length(gaps)
        gaps[index - 1][2] <= gaps[index][1] || throw(ArgumentError(
            "event gap intervals cannot overlap",
        ))
    end
    metadata_values = Dict{String,Any}(string(key) => value for (key, value) in pairs(metadata))

    EventWindow(
        candidate,
        event,
        t_start,
        t_end,
        peak,
        Bool(left_censored),
        Bool(right_censored),
        Bool(recovery_left),
        Bool(recovery_right),
        gaps,
        metadata_values,
    )
end

"""Non-overlapping events for one target, ordered by start time."""
struct EventWindowSet
    windows::Vector{EventWindow}
    function EventWindowSet(windows)
        values = EventWindow[window for window in windows]
        allequal(window.candidate_id for window in values) ||
            throw(ArgumentError("all event windows must belong to one target"))
        allunique(window.event_id for window in values) ||
            throw(ArgumentError("event IDs must be unique within a target"))
        sort!(values; by=window -> window.t_start)
        for index in 2:length(values)
            previous = values[index - 1]
            current = values[index]
            current.t_start > previous.t_end || throw(ArgumentError(
                "event windows for candidate $(current.candidate_id) cannot overlap or share a boundary",
            ))
        end
        new(values)
    end
end

EventWindowSet(windows::EventWindowSet) = windows
Base.length(windows::EventWindowSet) = length(windows.windows)
Base.isempty(windows::EventWindowSet) = isempty(windows.windows)
Base.iterate(windows::EventWindowSet, state...) = iterate(windows.windows, state...)
Base.getindex(windows::EventWindowSet, index) = windows.windows[index]

event_window_key(window::EventWindow) = (window.candidate_id, window.event_id)

"""
Return rows belonging to an event window, optionally unioned with context rows.

`context_selector` may be a Boolean vector or a closure accepting
`(observations, row_index, window)`. It is intended for global context such as
long-baseline monitoring. Reusing the same context in multiple independent
window fits is not a substitute for one hierarchical joint fit.
"""
function event_window_indices(
    observations,
    window::EventWindow;
    context_selector=nothing,
)
    times = scene_times(observations)
    indices = Int[]
    for index in eachindex(times)
        in_window = window.t_start <= times[index] <= window.t_end
        in_context = _scene_context_selected(context_selector, observations, index, window)
        (in_window || in_context) && push!(indices, index)
    end
    indices
end

function slice_event_window(
    observations,
    window::EventWindow;
    context_selector=nothing,
    subsetter=scene_subset_observations,
)
    indices = event_window_indices(observations, window; context_selector)
    subsetter(observations, indices)
end

"""Map each observation row to its full `(candidate_id, event_id)` key."""
function event_membership(observations, windows; outside=nothing)
    membership = Any[outside for _ in scene_times(observations)]
    for window in EventWindowSet(windows)
        for index in event_window_indices(observations, window)
            membership[index] = event_window_key(window)
        end
    end
    membership
end

function _scene_context_selected(selector, observations, index, window)
    selector === nothing && return false
    selector isa AbstractVector && return Bool(selector[index])
    applicable(selector, observations, index, window) || throw(ArgumentError(
        "context_selector must be a Boolean vector or accept (observations, index, window)",
    ))
    Bool(selector(observations, index, window))
end
