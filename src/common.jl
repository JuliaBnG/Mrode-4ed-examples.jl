# Helpers shared by all examples.

const NCHECKS = Ref(0)
const FAILED = String[]

"""
    check(label, got, ref; atol = 1e-3) -> Bool

Compare `got` with reference values (usually as printed, i.e. rounded,
in the book) and print a one-line verdict with the largest absolute
difference. Every comparison is counted, and failures are recorded for
[`run_examples`](@ref).
"""
function check(label, got, ref; atol = 1e-3)
    d = maximum(abs.(collect(Iterators.flatten(got)) .- collect(Iterators.flatten(ref))))
    ok = d ≤ atol
    @printf("  %-48s %s (max |Δ| = %.2e)\n", label, ok ? "ok" : "DIFFERS", d)
    NCHECKS[] += 1
    ok || push!(FAILED, label)
    ok
end

"""
    show_table(; digits = 3, cols...)
    show_table(df::DataFrame; digits = 3)

Print named columns, or a DataFrame, as a rounded table. Floating-point
columns, including those with `missing` values, are rounded (and `-0.0`
shown as `0.0`).
"""
show_table(; digits = 3, cols...) =
    show_table(DataFrame([k => v for (k, v) in cols]); digits)

show_table(df::DataFrame; digits = 3) = println(
    mapcols(
        c -> nonmissingtype(eltype(c)) <: AbstractFloat ? round.(c; digits) .+ 0.0 : c,
        df,
    ),
)

"""
    list_examples() -> DataFrame

The catalogue of examples, one row per example, with columns `name`
(the function, e.g. `:ex_04_1`), `chapter`, `file` (relative to `src/`)
and `title`. Filter it like any other table, e.g.
`filter(:chapter => ==(11), list_examples())`.
"""
list_examples() = DataFrame(EXAMPLES)

_select(::Colon) = EXAMPLES
_select(ch::Integer) = filter(e -> e.chapter == ch, EXAMPLES)
_select(chs::AbstractVector{<:Integer}) = filter(e -> e.chapter in chs, EXAMPLES)
_select(name::Symbol) = filter(e -> e.name == name, EXAMPLES)
_select(names::AbstractVector{Symbol}) = filter(e -> e.name in names, EXAMPLES)

"""
    run_examples(selection = :; quiet = false) -> NamedTuple

Run examples and summarise their comparisons with the book. `selection`
is `:` (all), a chapter number or vector of chapters, or an example name
(e.g. `:ex_11_2`) or vector of names. With `quiet = true` the output of
the examples is suppressed. Returns, per example, the number of checks
and the labels of those that failed, plus the totals.
"""
function run_examples(selection = :; quiet = false)
    sel = _select(selection)
    isempty(sel) && throw(ArgumentError("no example matches $selection"))
    results = map(sel) do e
        n0, f0 = NCHECKS[], length(FAILED)
        quiet || println("\n", "="^72, "\n", e.name, " – ", e.title)
        f = getfield(@__MODULE__, e.name)
        quiet ? redirect_stdout(f, devnull) : f()
        (name = e.name, checks = NCHECKS[] - n0, failed = FAILED[(f0+1):end])
    end
    nfail = sum(length(r.failed) for r in results)
    total = sum(r.checks for r in results)
    @printf("\n%d examples, %d checks, %d failed\n", length(results), total, nfail)
    for r in results, l in r.failed
        println("  ", r.name, ": ", l)
    end
    (examples = results, checks = total, failed = nfail)
end
