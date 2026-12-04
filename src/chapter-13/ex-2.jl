"""
    ex_13_2() -> NamedTuple

Example 13.2: Solving directly for total genetic merit ``\\mathbf{g} = \\mathbf{a} +
\\mathbf{d}`` (Mrode & Pocrnic, 2023, Section 13.3.2).

# Model Formulation
Instead of setting up two sets of genetic equations (additive ``\\mathbf{a}`` and dominance
``\\mathbf{d}``), total genetic merit ``\\mathbf{g} = \\mathbf{a} + \\mathbf{d}`` can be
evaluated directly in a single random effect:
```math
\\mathbf{y} = \\mathbf{X}\\mathbf{b} + \\mathbf{Z}\\mathbf{g} + \\mathbf{e}
```
where:
- ``\\mathrm{var}(\\mathbf{g}) = \\mathbf{V} = \\mathbf{A} \\sigma_a^2 + \\mathbf{D}
  \\sigma_d^2``.
- Inverse covariance: ``\\mathbf{V}^{-1} = (\\mathbf{A} \\sigma_a^2 + \\mathbf{D}
  \\sigma_d^2)^{-1}``.
-  Post-recovery of individual additive and dominance components from total merit
  ``\\hat{\\mathbf{g}}``:
  ```math
  \\hat{\\mathbf{a}} = \\sigma_a^2 \\mathbf{A} \\mathbf{V}^{-1} \\hat{\\mathbf{g}}, \\quad
      \\hat{\\mathbf{d}} = \\sigma_d^2 \\mathbf{D} \\mathbf{V}^{-1} \\hat{\\mathbf{g}}
  ```
- This yields identical solutions to the separate model of Example 13.1 while halving the
  number of random genetic equations.

# Key Concepts Illustrated
1. **One genetic effect**: the MME ``[\\mathbf{X}'\\mathbf{X}\\ \\mathbf{X}'\\mathbf{Z};\\
   \\mathbf{Z}'\\mathbf{X}\\ \\mathbf{Z}'\\mathbf{Z} + \\sigma_e^2 \\mathbf{V}^{-1}]`` are
   written out and compared with `mme`; ``\\hat{\\mathbf{a}}`` and ``\\hat{\\mathbf{d}}``
   are recovered from ``\\hat{\\mathbf{g}}`` and compared with the separate model of Example
   13.1, fitted here.
2. **Tables**: ``\\hat{\\mathbf{g}}``, ``\\hat{\\mathbf{a}}`` and ``\\hat{\\mathbf{d}}`` are
   added as columns of the pig table.

# Returns
A `NamedTuple` with fields:
- `b`: Fixed pen effects.
- `g`: Vector of total genetic merit ``\\hat{\\mathbf{g}} = \\hat{\\mathbf{a}} +
  \\hat{\\mathbf{d}}`` for all 12 pigs.
- `a`: Recovered additive breeding values.
- `d`: Recovered dominance deviations.
- `ped`: The pigs with columns `g`, `bv` and `dv` added.
"""
function ex_13_2()
    println("Example 13.2: total genetic merit")

    # 1. Pigs (one row per pig, records on pigs 5–12) and the covariance matrix
    #    of total genetic merit, V = Aσ²a + Dσ²d
    (; ped, σ²a, σ²d, σ²e) = data_13_1()
    rec = dropmissing(ped, :ww)
    A, D = nrm(ped), drm(ped)
    V = σ²a * A + σ²d * D
    Vi = inv(V)

    # 2. MME for g with one genetic effect (R = Iσ²e): [X'X X'Z; Z'X Z'Z + σ²e V⁻¹]
    y = rec.ww
    X, _ = incidence(rec.pen)
    Z = incidence(rec.pig, nrow(ped))
    #! format: off
    lhs = [
        X'X  X'Z
        Z'X  Z'Z + σ²e * Vi
    ]
    #! format: on
    m = mme(y, X, [RandomEffect(Z, Vi, 1.0)]; σ²e)
    check("mme() LHS = [X'X X'Z; Z'X Z'Z + σ²e V⁻¹]", m.lhs, lhs; atol = 1e-10)
    x = lhs \ [X'y; Z'y]
    b, g = x[m.blocks[1]], x[m.blocks[2]]

    check("pen", b, [16.980, 20.030])
    check(
        "total genetic merit",
        g,
        [
            -0.160,
            -0.160,
            0.059,
            0.819,
            -0.184,
            1.963,
            0.792,
            -1.991,
            -0.349,
            -2.683,
            2.489,
            -0.078,
        ],
    )

    # 3. Post-recovery of additive and dominance components:
    #    â = σ²a A V⁻¹ g,   d̂ = σ²d D V⁻¹ g, so that â + d̂ = ĝ
    a = σ²a * A * (Vi * g)
    d = σ²d * D * (Vi * g)
    check("â + d̂ = ĝ", a + d, g; atol = 1e-10)

    # 4. The separate model of Example 13.1, T = [X Z Z], gives the same â and d̂
    T = [X Z Z]
    Σ = blockdiag(spzeros(2, 2), sparse(σ²e / σ²a * ainv(ped)), sparse(σ²e / σ²d * inv(D)))
    xs = (T'T + Σ) \ (T'y)
    N = nrow(ped)
    check("â = σ²a A V⁻¹ ĝ (Example 13.1)", a, xs[2 .+ (1:N)]; atol = 1e-8)
    check("d̂ = σ²d D V⁻¹ ĝ (Example 13.1)", d, xs[2+N .+ (1:N)]; atol = 1e-8)

    ped.g, ped.bv, ped.dv = g, a, d
    show_table(ped)

    (; b, g, a, d, ped)
end
