/-
  AuditAll.lean
  Complete axiom audit for HoneCore.

  `VerifyAxioms.lean` prints the axioms of a hand-written list of theorems. This file
  needs no list: it walks the compiled environment, takes every declaration that was
  defined in a `HoneCore` module, and fails if any of them

    * depends on an axiom (`propext`, `Classical.choice`, `Quot.sound`, `sorryAx`, ...),
    * is itself an `axiom`, an `opaque` constant, or a hand-written `unsafe` definition,

  or if any `HoneCore` module imports something other than `Init` or another
  `HoneCore` module. It imports `Lean` to do this; `HoneCore` itself stays `Init`-only.

  Run:  lake build && lake env lean AuditAll.lean
-/
import Lean
import HoneCore

open Lean Elab Command

private def inHoneCore (m : Name) : Bool := m.getRoot == `HoneCore

elab "#audit_honecore" : command => do
  let env ← getEnv
  let modNames := env.header.moduleNames
  -- 1. Import discipline: HoneCore modules may import only Init and HoneCore modules.
  let mut badImports : Array String := #[]
  let mut nMods := 0
  for i in [0:modNames.size] do
    let m := modNames[i]!
    if inHoneCore m then
      nMods := nMods + 1
      for imp in env.header.moduleData[i]!.imports do
        unless imp.module == `Init || inHoneCore imp.module do
          badImports := badImports.push s!"{m} imports {imp.module}"
  -- 2. Every declaration defined in a HoneCore module.
  let mut nDecls := 0
  let mut nThms := 0
  let mut bad : Array String := #[]
  for (name, info) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? name | continue
    unless inHoneCore modNames[idx.toNat]! do continue
    nDecls := nDecls + 1
    if info matches .thmInfo _ then nThms := nThms + 1
    if info matches .axiomInfo _ then bad := bad.push s!"{name}: declared as an axiom"
    if info matches .opaqueInfo _ then bad := bad.push s!"{name}: opaque constant"
    -- Compiler-generated runtime helpers (names with a `_` component, e.g. `Trit.ctorIdx._impl`)
    -- may be `unsafe`; the kernel never lets a theorem refer to them. Flag only written ones.
    if info.isUnsafe && !name.isInternal then bad := bad.push s!"{name}: unsafe"
    let axs ← liftCoreM (collectAxioms name)
    unless axs.isEmpty do
      bad := bad.push s!"{name}: depends on axioms {axs.toList}"
  logInfo m!"HoneCore audit: {nMods} modules, {nDecls} declarations, {nThms} theorems"
  unless badImports.isEmpty do
    throwError "HoneCore audit FAILED (imports):\n{String.intercalate "\n" badImports.toList}"
  unless bad.isEmpty do
    throwError "HoneCore audit FAILED ({bad.size} declarations):\n{String.intercalate "\n" bad.toList}"
  if nThms == 0 then throwError "HoneCore audit FAILED: no theorems found (is HoneCore built?)"
  logInfo m!"HoneCore audit PASSED: {nThms}/{nThms} theorems and {nDecls}/{nDecls} declarations depend on no axioms"

#audit_honecore
