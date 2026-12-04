"""
    ex_15_1() -> ThresholdResult

Example 15.1: Threshold (probit) sire model for calving ease in three ordered categories
(Mrode & Pocrnic, 2023, Sections 15.1–15.2; Gianola & Foulley, 1983; Harville & Mee, 1984).

# Model Formulation and Theory
Calving ease is scored in 3 ordered categories (1 = normal, 2 = slight difficulty, 3 =
extreme difficulty) governed by an underlying unobservable continuous liability ``\\ell``:
```math
\\boldsymbol{\\ell} = \\mathbf{X}\\mathbf{b} + \\mathbf{Z} \\mathbf{s} + \\mathbf{e},
    \\quad e \\sim N(0, 1)
```
with fixed thresholds ``t_1 < t_2`` (setting ``t_0 = -\\infty, t_3 = +\\infty``) such that
an observation falls in category ``k`` if ``t_{k-1} < \\ell \\le t_k``. The probability of
observing category ``k`` given linear predictor ``\\eta = \\mathbf{x}' \\mathbf{b} +
\\mathbf{z}' \\mathbf{s}`` is:
```math
P(Y = k \\mid \\eta) = \\Phi(t_k - \\eta) - \\Phi(t_{k-1} - \\eta)
```
where:
- ``\\Phi(\\cdot)`` is the standard normal cumulative distribution function (probit link).
-  The residual variance on the liability scale is set to ``\\sigma_e^2 = 1.0`` for
  identifiability.
-  Sire transmitting ability variance on the liability scale is ``\\sigma_s^2 = 1/19``
  (variance ratio ``\\alpha = 19``).
-  Thresholds ``\\mathbf{t}`` and location parameters ``\\boldsymbol{\\theta} =
  [\\mathbf{b}; \\mathbf{s}]`` are estimated jointly by Fisher scoring (iteratively
  reweighted generalized linear mixed model via `threshold_model`).
- Category probabilities by sire subclass are computed with `category_probabilities`.

# Key Concepts Illustrated
1. **Subclass counts vs individual calving records**: The data in Table 15.2 are entered as
   a `DataFrame` with one row per herd–sex–sire subclass and the counts (`n1`, `n2`, `n3`)
   in each calving-ease category. For the linear sire model comparison, we expand the
   subclass counts to one row per calving using `stack` and row repetition.
2. **Fisher scoring on the liability scale**: Thresholds ``\\mathbf{t} = [t_1, t_2]``, fixed
   herd and sex effects ``\\mathbf{b}``, and sire transmitting abilities ``\\mathbf{u}`` are
   estimated jointly via `threshold_model` (with herd 1 and male constrained to zero), and
   asymptotic standard errors are obtained from the inverse information matrix.
3. **Translating liability solutions back to the probability scale**: Because
   ``\\hat{\\mathbf{u}}`` is on the underlying standard-normal liability scale, we compute
   the predicted probability of each calving-ease category for a given sire as ``P_k =
   \\Phi(t_k - \\eta) - \\Phi(t_{k-1} - \\eta)`` (checked against `category_probabilities`),
   both for a specific subclass (female calves in herd 1) and averaged across all four herd
   × sex subclasses. All sire solutions and probabilities are collected in a `sires` table.

# Note on Text Discrepancy
The linear-model column in Table 15.3 of the book cannot be reproduced from the category
counts in Table 15.2, and sire 4's category probabilities in the book differ by 0.003.

# Returns
A `ThresholdResult` object containing converged thresholds `t`, fixed effects `b`, sire
effects `u`, coefficient matrix `lhs`, iteration count `iterations`, and `history`.
"""
function ex_15_1()
    println("Example 15.1: threshold model for calving ease")

    # 1. Calving ease: one row per herd–sex–sire subclass, with the number of
    #    calvings in categories 1–3
    sub = DataFrame(
        herd = [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        sex = split("M F M F M F M F M F M M F M F M M F F M"),
        sire = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4],
        n1 = [1, 1, 1, 0, 1, 3, 1, 0, 1, 2, 1, 0, 1, 1, 0, 0, 0, 1, 2, 2],
        n2 = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
        n3 = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0],
    )
    println(sub)
    N = Matrix(sub[:, [:n1, :n2, :n3]])

    # 2. Sire pedigree and relationship matrix
    sped = DataFrame(sire = [0, 0, 1, 3], dam = [0, 0, 0, 0])
    Ai = Matrix(ainv(sped))

    # 3. Design matrices and threshold model fitting (Gianola & Foulley, 1983)
    X = [first(incidence(sub.herd)) first(incidence(sub.sex; levels = ["M", "F"]))]
    Z, _ = incidence(sub.sire)
    r = threshold_model(N, X, Z, Ai, 19; t0 = [0.468, 1.080], zero = [1, 3])

    check(
        "after iteration 1: t, b, u",
        r.history[:, 1],
        [
            0.441008,
            1.044792,
            0,
            0.286869,
            0,
            -0.358323,
            -0.041528,
            0.057853,
            0.039850,
            -0.065178,
        ];
        atol = 1e-5,
    )
    check(
        "after iteration 2",
        r.history[:, 2],
        [0.4375, 1.0661, 0, 0.2763, 0, -0.3577, -0.0431, 0.0586, 0.0410, -0.0653];
        atol = 1e-4,
    )
    println("  converged after ", r.iterations, " iterations")

    # 4. Standard errors from the inverted Fisher information / coefficient matrix
    keep = setdiff(1:10, [3, 5])
    C = zeros(10, 10)
    C[keep, keep] = inv(r.lhs[keep, keep])
    se = sqrt.(diag(C))

    show_table(
        effect = [
            "t1",
            "t2",
            "herd 1",
            "herd 2",
            "male",
            "female",
            "sire " .* string.(1:4)...,
        ],
        solution = [r.t; r.b; r.u],
        se = se;
        digits = 4,
    )
    check(
        "final solutions",
        [r.t; r.b; r.u],
        [0.4378, 1.0675, 0, 0.2774, 0, -0.3590, -0.0434, 0.0592, 0.0412, -0.0660];
        atol = 1e-4,
    )
    check(
        "standard errors",
        se[[1, 2, 4, 6, 7, 8, 9, 10]],
        [0.44, 0.47, 0.49, 0.48, 0.22, 0.21, 0.22, 0.22];
        atol = 0.005,
    )

    # 5. Sire-specific category probabilities:
    #    (a) For female calves in herd–year 1:
    #        Pₖ = Φ(tₖ - η) - Φ(tₖ₋₁ - η), with t₀ = -∞ and t₃ = ∞
    η = r.b[1] + r.b[4] .+ r.u
    P = category_probabilities(r.t, η)
    Fc = [cdf(Normal(), tk - e) for e in η, tk in [-Inf; r.t; Inf]]
    check("Pₖ = Φ(tₖ - η) - Φ(tₖ₋₁ - η)", diff(Fc; dims = 2), P; atol = 1e-12)
    check(
        "P(category | herd 1, female, sire)",
        P,
        [0.800 0.129 0.071; 0.770 0.145 0.086; 0.775 0.142 0.083; 0.803 0.129 0.068];
        atol = 3e-3,
    )

    #    (b) Marginal probabilities averaged over the four herd–year × sex subclasses:
    Pbar =
        sum(category_probabilities(r.t, r.b[h] + r.b[2+s] .+ r.u) for h = 1:2, s = 1:2) ./ 4
    check(
        "P(category | sire), all subclasses",
        Pbar,
        [0.695 0.175 0.131; 0.659 0.188 0.153; 0.665 0.186 0.149; 0.702 0.172 0.126];
        atol = 2e-3,
    )

    # 6. Comparison with linear sire model on raw category scores (1, 2, 3):
    #    one row per calving, by stacking the counts and repeating each row
    long = stack(sub, [:n1, :n2, :n3]; variable_name = :score, value_name = :n)
    long.row = repeat(1:nrow(sub), 3)           # subclass of each row
    rec = long[reduce(vcat, fill.(1:nrow(long), long.n)), :]   # row i, n[i] times
    rec.score = parse.(Int, chop.(rec.score; head = 1, tail = 0))
    j, y = rec.row, Float64.(rec.score)
    m = mme(y, X[j, :], [RandomEffect(Z[j, :], Ai, 1 / 19)]; σ²e = 1.0)
    x = solve_mme(m; zero = [1])
    println(
        "\nLinear model on the scores, herd 2, male and female: ",
        round.(x[2:4]; digits = 4),
    )

    sires = DataFrame(sire = 1:4, s = r.u, se = se[7:10], s_linear = x[5:8])
    sires.P1, sires.P2, sires.P3 = eachcol(P)
    sires.Pbar1, sires.Pbar2, sires.Pbar3 = eachcol(Pbar)
    println("\nSires: threshold-model solution and SE, linear-model solution, and category")
    println("probabilities for herd 1 females (P) and over all subclasses (Pbar):")
    show_table(sires; digits = 4)

    r
end
