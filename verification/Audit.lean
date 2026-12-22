import Lean
import Compass
import Coefficients
import Observations

/-! Check every declaration in the verification modules, not only a list of headlines.
Reject unexpected foundations, missing headline theorems, and a vacuous audit. -/

open Lean

set_option maxHeartbeats 4000000 in
run_cmd do
  let env ← getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let mut seen : NameSet := {}
  let mut modules : Nat := 0
  let mut statements : Nat := 0
  let mut observations : Nat := 0
  for name in env.header.moduleNames, data in env.header.moduleData do
    unless (`Compass).isPrefixOf name || [`NumLeanBridge, `IEEE, `Coefficients, `Underflow, `Observations].contains name do
      continue
    modules := modules + 1
    for c in data.constants do
      if c.isUnsafe then
        throwError "Unsafe project declaration {c.name}"
      let deps ← collectAxioms c.name
      for d in deps do
        unless allowed.contains d do
          throwError "Disallowed axiom {d} in {c.name}"
      seen := seen.insert c.name
      if c.isTheorem && !c.name.isInternal then
        statements := statements + 1
        if name == `Observations && c.name.toString.startsWith "Compass.Jax.Samples.observed_" then
          observations := observations + 1
  for t in [``Compass.family_clamps, ``Compass.family_uniform, ``Compass.geometry,
      ``Compass.attenuation, ``Compass.paper_bound,
      ``Compass.stability_above_floor, ``Compass.radius_unfloored_optimal,
      ``Compass.compass_sharp, ``Compass.NS.five, ``Compass.NS.tight_bound,
      ``Compass.NS.optimal, ``Compass.NS.Example.spread_increases, ``Compass.NS.Example.order_reverses,
      ``Compass.Jax.factors_family, ``Compass.Jax.packed_nominal, ``Compass.Jax.packed_stability,
      ``Compass.NS.inexact_input, ``Compass.Jax.packed_residual, ``Compass.Jax.stored_error,
      ``Compass.Rounding.gate32, ``Compass.Rounding.radius32, ``Compass.Rounding.roundedDot,
      ``Compass.Rounding.active_update32,
      ``Compass.Rounding.binary64, ``Compass.Rounding.certify, ``Compass.Rounding.certify_matrix,
      ``Compass.Jax.Samples.wide_eq, ``Compass.Jax.Samples.tall_eq,
      ``Compass.Jax.Samples.square_underflows] do
    unless seen.contains t do throwError "Missing {t} in the audit"
  if observations < 17 then throwError "Incomplete CPU observation proofs"
  logInfo m!"Passed axiom audit for {statements} theorem declarations in {modules} modules, including {observations} reference CPU certificates."
