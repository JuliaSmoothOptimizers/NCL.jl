# NCL could report first_order at a point that violates the constraints (#120) or where
# complementarity is not satisfied (#122). Count such a row as a false solve so that runs
# before and after the fixes compare on actual solves.

const FEAS_TOL = 1.0e-6
const OPT_TOL = 1.0e-6

# Relabel rows with status first_order whose constraint violation exceeds feas_tol, or whose
# complementarity exceeds opt_tol, as false_solve, and return their number. The violation of
# each constraint is relative to max(1, |cᵢ(x)|), as in NCL's convergence test, when the file
# has that column; otherwise it is absolute. Columns a file lacks are not checked.
function mark_false_solves!(df; feas_tol = FEAS_TOL, opt_tol = OPT_TOL)
  bad = falses(nrow(df))
  col = hasproperty(df, :scaled_primal_feas) ? :scaled_primal_feas : :primal_feas
  hasproperty(df, col) && (bad .|= .!(df[!, col] .≤ feas_tol))
  hasproperty(df, :complementarity) && (bad .|= .!(df.complementarity .≤ opt_tol))
  bad .&= df.status .== "first_order"
  df.status[bad] .= "false_solve"
  return count(bad)
end
