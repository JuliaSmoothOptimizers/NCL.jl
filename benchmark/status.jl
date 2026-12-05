# NCL could report first_order at a point that violates the constraints (#120). Count such a
# row as a false solve so that runs before and after the fix compare on actual solves.

const FEAS_TOL = 1.0e-6

# Relabel rows with status first_order whose constraint violation exceeds feas_tol as
# false_solve, and return their number. The violation of each constraint is relative to
# max(1, |cᵢ(x)|), as in NCL's convergence test, when the file has that column; otherwise
# it is absolute. Files written before the primal_feas column are left as is.
function mark_false_solves!(df; feas_tol = FEAS_TOL)
  col = hasproperty(df, :scaled_primal_feas) ? :scaled_primal_feas : :primal_feas
  hasproperty(df, col) || return 0
  bad = (df.status .== "first_order") .& .!(df[!, col] .≤ feas_tol)
  df.status[bad] .= "false_solve"
  return count(bad)
end
